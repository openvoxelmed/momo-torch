"""Differentiable pelvis motion over fixed patient-specific anatomical inputs.

Shared PyTorch anatomy preprocessing in :mod:`momo.heuristics` supplies
propagated image-axis directions and full signed distances on CPU or CUDA. This
model uses physical world/LPS millimetres, smooth surrogate support, and
reference-anchored forward fields rather than the heuristic model's
amplitude-dependent hard support or voxel-displacement convention.
"""

from dataclasses import dataclass
from math import isfinite, pi

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .differentiable_motion import _inverse_softplus
from .field_operations import invert_displacement, warp_volume
from .heuristics import PelvisParameters, pelvis_anatomy


@dataclass(frozen=True)
class FixedPelvisMotionGeometry:
    """Dimensionless world/LPS directions and positive-inside distances in mm."""

    motion_basis: Tensor
    surrogate_signed_distance: Tensor
    no_deformation_signed_distance: Tensor
    spacing_xyz: Tensor
    direction_lps: Tensor

    def __post_init__(self):
        basis = torch.as_tensor(self.motion_basis, dtype=torch.float32)
        if basis.ndim != 4 or basis.shape[-1] != 3 or min(basis.shape[:3]) < 1:
            raise ValueError('motion_basis must have shape (D,H,W,3)')
        object.__setattr__(self, 'motion_basis', basis)
        for name in ('surrogate_signed_distance', 'no_deformation_signed_distance'):
            value = torch.as_tensor(getattr(self, name), dtype=basis.dtype, device=basis.device)
            if value.shape != basis.shape[:3]:
                raise ValueError(f'{name} must match the motion basis spatial shape')
            object.__setattr__(self, name, value)
        spacing = torch.as_tensor(self.spacing_xyz, dtype=basis.dtype, device=basis.device)
        direction = torch.as_tensor(self.direction_lps, dtype=basis.dtype, device=basis.device)
        if spacing.shape != (3,) or (spacing <= 0).any():
            raise ValueError('spacing_xyz must contain three positive values')
        if direction.shape != (3, 3) or not torch.allclose(
            direction.T @ direction, torch.eye(3, device=basis.device), atol=1e-5,
        ):
            raise ValueError('direction_lps must be orthonormal (3,3)')
        object.__setattr__(self, 'spacing_xyz', spacing)
        object.__setattr__(self, 'direction_lps', direction)
        if any(not torch.isfinite(value).all() for value in vars(self).values()):
            raise ValueError('fixed geometry must be finite')

    @property
    def spatial_shape(self):
        return tuple(self.motion_basis.shape[:3])


def preprocess_pelvis_geometry(
    volume,
    surrogate_mask,
    *,
    parameters: PelvisParameters | None = None,
    device: torch.device | str | None = None,
) -> FixedPelvisMotionGeometry:
    """Run the PyTorch pelvis anatomy preparation once on CPU or CUDA.

    Both inputs are 3D SimpleITK images. The bowel surrogate must already be on
    the CT lattice; segmentation is explicit and outside this function. The
    retained direction basis includes the preferred-direction attenuation from
    :func:`momo.heuristics.pelvis_anatomy`. Its vectors are directions, not
    voxel displacements: rotate by image direction, without multiplying by
    spacing.
    """
    import numpy as np
    import SimpleITK as sitk

    if not isinstance(volume, sitk.Image) or not isinstance(surrogate_mask, sitk.Image):
        raise TypeError('volume and surrogate_mask must be SimpleITK images')
    if volume.GetDimension() != 3 or surrogate_mask.GetDimension() != 3:
        raise ValueError('volume and surrogate must be 3D')
    if volume.GetSize() != surrogate_mask.GetSize() or any(
        not np.allclose(getattr(volume, name)(), getattr(surrogate_mask, name)())
        for name in ('GetSpacing', 'GetOrigin', 'GetDirection')
    ):
        raise ValueError('surrogate must share the CT physical lattice')
    surrogate_array = np.ascontiguousarray(sitk.GetArrayFromImage(surrogate_mask) != 0, dtype=bool)
    if not np.any(surrogate_array):
        raise ValueError('surrogate mask is empty')

    target_device = torch.device('cpu') if device is None else torch.device(device)
    ct = torch.from_numpy(
        np.ascontiguousarray(sitk.GetArrayFromImage(volume), dtype=np.float32)
    ).to(device=target_device)
    surrogate = torch.from_numpy(surrogate_array).to(device=target_device)
    spacing = volume.GetSpacing()
    anatomy = pelvis_anatomy(ct, surrogate, spacing, parameters=parameters)
    direction = torch.tensor(
        volume.GetDirection(), dtype=torch.float32, device=target_device
    ).reshape(3, 3)
    return FixedPelvisMotionGeometry(
        motion_basis=anatomy['direction'] @ direction.T,
        surrogate_signed_distance=anatomy['surrogate_signed_distance'],
        no_deformation_signed_distance=anatomy['no_deformation_signed_distance'],
        spacing_xyz=torch.tensor(spacing, dtype=torch.float32, device=target_device),
        direction_lps=direction,
    )


@dataclass(frozen=True)
class PelvisMotionInitialValues:
    lr_amplitude_mm: float = 3.0
    ap_amplitude_mm: float = 3.0
    si_amplitude_mm: float = 3.0
    support_mm: float = 40.0
    support_blend_mm: float = 5.0
    no_deformation_blend_mm: float = 30.0
    inhale_exponent: float = 1.0
    exhale_exponent: float = 1.0

    def __post_init__(self):
        for name, value in vars(self).items():
            if not isfinite(value) or value < 0 or (not name.endswith('amplitude_mm') and value == 0):
                raise ValueError(f'{name} must be finite and positive (amplitudes may be zero)')


class DifferentiablePelvisMotion(nn.Module):
    """Forward reference-to-phase fields in world/LPS mm, `(P,D,H,W,3)`.

    Scalar phase returns `(D,H,W,3)`. Positive amplitudes scale world-axis
    components of the fixed anatomical basis. No-deformation regions remain
    exactly fixed; a cubic smoothstep blends to mobile tissue outside them.
    Phase and volume gradients are preserved. Folding is not prevented.
    """

    def __init__(self, geometry: FixedPelvisMotionGeometry, *, reference_phase=0.5,
                 initial: PelvisMotionInitialValues | None = None):
        super().__init__()
        if not 0 <= reference_phase < 1:
            raise ValueError('reference_phase must be in [0,1)')
        self.reference_phase = float(reference_phase)
        for name, value in vars(geometry).items():
            self.register_buffer(name, value.detach().clone())
        initial = initial or PelvisMotionInitialValues()
        for name, value in vars(initial).items():
            self.register_parameter('raw_' + name.removesuffix('_mm'),
                                    nn.Parameter(torch.tensor(_inverse_softplus(value))))
        self.raw_global_phase = nn.Parameter(torch.tensor(0.0))
        self.to(device=self.motion_basis.device, dtype=self.motion_basis.dtype)

    @staticmethod
    def _positive(raw):
        return F.softplus(raw) + 1e-4

    def _temporal_state(self, phases):
        angle = 2 * pi * (phases + 0.5 * self.raw_global_phase.tanh())
        sine = angle.sin()
        inhale = torch.sigmoid(12 * angle.cos())
        exponent = inhale * self._positive(self.raw_inhale_exponent) + (
            1 - inhale
        ) * self._positive(self.raw_exhale_exponent)
        return sine * (sine.abs() + 1e-6).pow(exponent - 1)

    def spatial_field(self):
        amplitudes = torch.stack([
            self._positive(getattr(self, f'raw_{axis}_amplitude')) for axis in ('lr', 'ap', 'si')
        ])
        support = torch.sigmoid(
            (self.surrogate_signed_distance + self._positive(self.raw_support))
            / self._positive(self.raw_support_blend)
        )
        mobility = (-self.no_deformation_signed_distance
                    / self._positive(self.raw_no_deformation_blend)).clamp(0, 1)
        mobility = mobility.square() * (3 - 2 * mobility)
        return self.motion_basis * amplitudes * (support * mobility)[..., None]

    def forward(self, phases):
        phases = torch.as_tensor(phases, dtype=self.motion_basis.dtype, device=self.motion_basis.device)
        scalar = phases.ndim == 0
        if scalar:
            phases = phases[None]
        if phases.ndim != 1 or phases.numel() == 0 or not torch.isfinite(phases).all():
            raise ValueError('phases must be finite and scalar or nonempty one-dimensional')
        state = self._temporal_state(phases) - self._temporal_state(phases.new_tensor(self.reference_phase))
        field = state[:, None, None, None, None] * self.spatial_field()[None]
        return field[0] if scalar else field

    def warp(self, reference_volume, phases, *, inverse_iterations=20, padding_mode='border'):
        if reference_volume.ndim != 5:
            raise ValueError('reference_volume must have shape (N,C,D,H,W)')
        forward = self(phases)
        if forward.ndim == 4:
            forward = forward[None]
        if reference_volume.shape[0] == 1:
            reference_volume = reference_volume.expand(forward.shape[0], -1, -1, -1, -1)
        pull = invert_displacement(forward, self.spacing_xyz, self.direction_lps,
                                   iterations=inverse_iterations)
        return warp_volume(reference_volume, pull, self.spacing_xyz, self.direction_lps,
                           padding_mode=padding_mode)

    def parameter_groups(self):
        return {
            'temporal': [self.raw_global_phase, self.raw_inhale_exponent, self.raw_exhale_exponent],
            'amplitudes': [self.raw_lr_amplitude, self.raw_ap_amplitude, self.raw_si_amplitude],
            'spatial': [self.raw_support, self.raw_support_blend, self.raw_no_deformation_blend],
        }

    def physical_parameters(self):
        values = {name: self._positive(getattr(self, 'raw_' + name.removesuffix('_mm')))
                  for name in vars(PelvisMotionInitialValues())}
        values['global_phase_cycles'] = 0.5 * self.raw_global_phase.tanh()
        return values

    def get_extra_state(self):
        return {'reference_phase': self.reference_phase, 'model': 'pelvis_v1'}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError(f'construct the pelvis model with checkpoint settings: {state}')
