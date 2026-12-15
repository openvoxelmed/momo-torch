"""Anatomy-driven heuristic motion models and shared PyTorch anatomy preprocessing.

The ``*_fields`` functions return motion fields in the voxel pull convention:
``(x, y, z)`` displacements in voxels that pull the reference CT,
``moving(p) = ct(p + u(p))``. The ``*_motion`` builders turn them into
composable motion models whose fields are the same pull displacements in
world/LPS mm, ready for ``warp_volume``. Each organ is its own term; how the
terms are merged is the composition.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from .anatomy import (
    close_sphere,
    divide,
    erode,
    open_sphere,
    propagate,
    signed_distance,
    surface_normals,
)
from .motion import DirectionalMotion, MotionModel

VOXELS = (1.0, 1.0, 1.0)


def _ramp(distance: Tensor, offset: float, blend: float) -> Tensor:
    """1 where distance > -offset, falling linearly to 0 over ``blend``."""
    return torch.where(distance > -offset, 1.0, (1 + divide(distance + offset, blend)).clip(0, 1))


def _fixed(mask: Tensor, spacing: Sequence[float], blend: float) -> Tensor:
    """1 inside the mask, falling linearly to 0 over ``blend`` mm outside it."""
    distance = signed_distance(mask, spacing, blend)
    return torch.where(distance > 0, 1.0, (1 + divide(distance, blend)).clip(0, 1))


def _surface_directions(volume: Tensor, surface: Tensor, spacing, min_gradient: float):
    """Surface normals spread into the volume, and the voxel distance to the surface."""
    normals, valid = surface_normals(volume, surface, spacing, min_gradient)
    distance = signed_distance(valid, VOXELS)
    return propagate(normals, valid, distance.abs()), distance


@dataclass(frozen=True)
class ThoraxParameters:
    """Parameters for thorax heuristic motion fields."""

    min_gradient_heart: float = -200.0
    min_gradient_lung: float = -800.0
    heart_blend: float = 5.0
    lung_blend: float = 10.0
    lung_trend: tuple[float, float, float] = (0.0, -0.5, 1.0)
    opening_radius: float = 3.0
    closing_radius: float = 21.0
    fixed_blend: float = 10.0
    # sliding=False (default) is the legacy lung field: everything within
    # lung_support of the lung surface, ribs and chest wall included, moves with
    # the lung trend, as in breathing. sliding=True lets the lung slide along the
    # chest wall instead; the settings below only apply then.
    sliding: bool = False
    # Outside the lung and heart only the trend's push along the lung surface
    # normal is kept, blended in over this many mm. So ribs and chest wall are
    # not dragged along the lung, while the liver still follows the diaphragm.
    lung_trend_blend: float = 5.0
    # Fraction of the lung motion left at the apex; it falls linearly from 1 at
    # the lung base.
    lung_apex_weight: float = 0.3


def _organ_directions(mask, spacing, support, blend, min_gradient, p: ThoraxParameters):
    if not mask.any():   # organ outside the field of view (e.g. no heart in an abdomen CT): no motion from it
        return mask.new_zeros((*mask.shape, 3), dtype=torch.float32), mask.new_zeros(mask.shape, dtype=torch.float32)
    mask = close_sphere(open_sphere(mask, spacing, p.opening_radius), spacing, p.closing_radius)
    surface = mask ^ erode(mask)
    directions, distance = _surface_directions(mask.float(), surface, spacing, min_gradient)
    return directions, _ramp(distance, support, blend)


def thorax_fields(
    lung: Tensor,
    heart: Tensor,
    spine: Tensor,
    spacing: Sequence[float],
    *,
    lung_support: float,
    heart_support: float,
    parameters: ThoraxParameters | None = None,
    direction: Tensor | None = None,
) -> dict[str, Tensor]:
    """Unit-state lung and heart fields and the mobility weight (0 on the spine).

    ``lung_support``/``heart_support`` set, in voxels, how far motion extends
    beyond the organ surface before fading out. They do not scale the
    displacement. ``direction`` is the image direction matrix; it is only used
    to find which end of the lung is the apex (default: the last slice is
    superior).
    """
    p = parameters or ThoraxParameters()
    directions, weight = _organ_directions(heart, spacing, heart_support, p.heart_blend, p.min_gradient_heart, p)
    heart_field = directions * weight[..., None]
    directions, weight = _organ_directions(lung, spacing, lung_support, p.lung_blend, p.min_gradient_lung, p)
    trend = torch.tensor(p.lung_trend, device=lung.device).expand_as(directions)
    if not p.sliding:
        lung_field = (directions + trend) * weight[..., None]
    else:
        # The whole lung moves; the legacy ramp would fade motion out towards
        # the lung centre. Outside the lung the ramp still fades it out.
        weight = torch.where(lung, 1.0, weight)
        normals = directions / directions.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        normal_trend = (trend * normals).sum(-1, keepdim=True) * normals
        inside = _fixed(lung | heart, spacing, p.lung_trend_blend)[..., None]
        trend = inside * trend + (1 - inside) * normal_trend
        lung_field = (directions + trend) * weight[..., None]
        superior_is_last = direction is None or direction[2, 2] > 0
        lung_field = lung_field * lung_height_weight(lung, p.lung_apex_weight, superior_is_last)[..., None]
    mobility = 1 - _fixed(spine, spacing, p.fixed_blend)
    return {"lung": lung_field, "heart": heart_field, "mobility": mobility}


@dataclass(frozen=True)
class PelvisParameters:
    """Parameters for pelvis anatomy preprocessing and heuristic motion fields."""

    min_gradient: float = 200.0
    support_factor: float = 8.0
    body_threshold: float = -300.0
    opening_radius: float = 3.0
    closing_radius: float = 11.0
    bone_threshold: float = 200.0
    min_bone_depth: float = 3.0
    bone_margin: float = 6.0
    fixed_blend: float = 30.0
    distant_threshold: float = 40.0
    distant_margin: float = 10.0
    main_direction: tuple[float, float, float] = (0.0, 1.0, 0.0)
    alignment_exponent: float = 1.0
    alignment_boost: float = 1.1


def pelvis_anatomy(
    ct: Tensor,
    surrogate: Tensor,
    spacing: Sequence[float],
    *,
    parameters: PelvisParameters | None = None,
    surrogate_max_distance: float = torch.inf,
    no_deformation_max_distance: float = torch.inf,
) -> dict[str, Tensor]:
    """Shared PyTorch pelvis anatomy preprocessing: directions, signed distances, and masks.

    Returns dimensionless image-axis motion ``direction`` (with preferred-direction
    attenuation), positive-inside ``surrogate_signed_distance`` and
    ``no_deformation_signed_distance`` in mm (full signed distances by default),
    and the ``body``, ``bone``, ``distant``, and ``no_deformation`` boolean masks.
    For a uniformly fixed or mobile grid, the fixed distance is zero or a
    large negative constant respectively, since there is no interface.
    """
    p = parameters or PelvisParameters()
    ct = ct.float()
    surrogate = surrogate.to(device=ct.device, dtype=torch.bool)
    if ct.ndim != 3 or surrogate.shape != ct.shape:
        raise ValueError("surrogate must match the CT spatial shape")
    if not surrogate.any():
        raise ValueError("surrogate mask is empty")

    if surrogate.all():
        raise ValueError("surrogate needs a background voxel")
    surrogate_distance = signed_distance(
        surrogate, spacing, max(surrogate_max_distance, p.distant_threshold)
    )

    body = open_sphere((ct >= p.body_threshold) & (ct <= 10000), spacing, p.opening_radius)
    body = close_sphere(body | surrogate, spacing, p.closing_radius)
    if body.all() or not body.any():
        raise ValueError("pelvis preprocessing requires a visible body surface")
    body_distance = signed_distance(body, spacing, p.min_bone_depth)
    surface = body ^ erode(body)
    values = torch.where(body, ct, -1000.0)
    directions, _ = _surface_directions(values, surface, spacing, p.min_gradient)

    # Attenuate directions that diverge from the main motion direction.
    x, y, z = directions.unbind(-1)
    length = (x * x + y * y + z * z).sqrt()
    main = torch.tensor(p.main_direction, dtype=torch.float64, device=ct.device)
    alignment = (directions * length[..., None]).double() @ main
    alignment = (p.alignment_boost * alignment.clamp_min(0)).clip(0, 1) ** p.alignment_exponent
    directions = (directions.double() * alignment[..., None]).float()

    bone = (ct >= p.bone_threshold) & (ct <= 10000) & (body_distance >= p.min_bone_depth)
    distant = body & (surrogate_distance < -p.distant_threshold)
    # Empty masks are common in cropped scans. They contribute no fixed tissue.
    no_deformation = torch.zeros_like(body)
    if bone.any():
        no_deformation |= signed_distance(bone, spacing, abs(p.bone_margin)) >= -p.bone_margin
    if distant.any():
        no_deformation |= signed_distance(distant, spacing, abs(p.distant_margin)) >= p.distant_margin

    if no_deformation.all():
        no_deformation_distance = torch.zeros_like(ct)
    elif no_deformation.any():
        no_deformation_distance = signed_distance(no_deformation, spacing, no_deformation_max_distance)
    else:
        # A finite proxy for minus infinity keeps the learnable blend saturated
        # at full mobility without introducing infinities into its gradients.
        no_deformation_distance = torch.full_like(ct, -max(1e6, p.fixed_blend))
    return {
        "direction": directions,
        "surrogate_signed_distance": surrogate_distance,
        "no_deformation_signed_distance": no_deformation_distance,
        "body": body,
        "bone": bone,
        "distant": distant,
        "no_deformation": no_deformation,
    }


def pelvis_fields(
    ct: Tensor,
    surrogate: Tensor,
    spacing: Sequence[float],
    *,
    amplitude: float,
    parameters: PelvisParameters | None = None,
) -> dict[str, Tensor]:
    """Direction field, its spatial weight and the mobility weight around a surrogate.

    The displacement at unit state is
    ``direction * (amplitude * weight * mobility)`` voxels. The support reaches
    ``support_factor * amplitude`` mm beyond the surrogate and fades over
    ``amplitude`` mm.
    """
    p = parameters or PelvisParameters()
    anatomy = pelvis_anatomy(
        ct,
        surrogate,
        spacing,
        parameters=p,
        surrogate_max_distance=max(p.distant_threshold, p.support_factor * amplitude),
        no_deformation_max_distance=p.fixed_blend,
    )
    support_mask = anatomy["surrogate_signed_distance"] >= -p.support_factor * amplitude
    if support_mask.all():
        weight = torch.ones_like(anatomy["surrogate_signed_distance"])
    else:
        support = signed_distance(support_mask, spacing, amplitude)
        weight = _ramp(support, 0.0, amplitude)
    no_deformation_distance = anatomy["no_deformation_signed_distance"]
    fixed_weight = _ramp(no_deformation_distance, 0.0, p.fixed_blend)
    return {
        "direction": anatomy["direction"],
        "weight": weight,
        "mobility": 1 - fixed_weight,
    }


def lung_height_weight(lung: Tensor, apex_weight: float, superior_is_last: bool = True) -> Tensor:
    """Per-slice weight ``(D,1,1)``: 1 at the lung base, ``apex_weight`` at the apex, linear between.

    Slices below the base (diaphragm, liver) keep 1, slices above the apex keep ``apex_weight``.
    """
    lung_slices = lung.flatten(1).any(1).nonzero().flatten()
    if len(lung_slices) == 0:
        raise ValueError("lung mask must be non-empty")
    base, apex = lung_slices.min(), lung_slices.max()
    if not superior_is_last:
        base, apex = apex, base
    span = (apex - base).item() or 1  # negative when the apex is the first slice
    slices = torch.arange(lung.shape[0], device=lung.device)
    height = ((slices - base) / span).clip(0, 1)  # 0 at the base, 1 at the apex
    return (1 - (1 - apex_weight) * height)[:, None, None]


def abdomen_weight(lung: Tensor, bowel: Tensor) -> Tensor:
    """Per-slice thorax weight ``(D,1,1)``: 1 at the lung, 0 at the bowel, linear between."""
    lung_slices = lung.flatten(1).any(1).nonzero().flatten().tolist()
    bowel_slices = bowel.flatten(1).any(1).nonzero().flatten().tolist()
    if not lung_slices or not bowel_slices:
        raise ValueError("lung and bowel masks must be non-empty")
    weight = torch.zeros(lung.shape[0], dtype=torch.float32, device=lung.device)
    if lung_slices[0] + lung_slices[-1] > bowel_slices[0] + bowel_slices[-1]:
        start, end = bowel_slices[-1], max(lung_slices[0], bowel_slices[-1] + 1)
        weight[start:end] = torch.linspace(0.0, 1.0, end - start)
        weight[end:] = 1.0
    else:
        start, end = lung_slices[-1], max(bowel_slices[0], lung_slices[-1] + 1)
        weight[:start] = 1.0
        weight[start:end] = torch.linspace(1.0, 0.0, end - start)
    return weight[:, None, None]


def voxel_to_world(field: Tensor, spacing: Sequence[float], direction: Tensor | None = None) -> Tensor:
    """Convert ``(x, y, z)`` voxel displacements to world/LPS mm."""
    field = field * torch.tensor(spacing, dtype=field.dtype, device=field.device)
    return field if direction is None else field @ direction.to(field).T


def thorax_motion(
    lung: Tensor,
    heart: Tensor,
    spine: Tensor,
    spacing: Sequence[float],
    *,
    breathing: nn.Module,
    heartbeat: nn.Module,
    lung_support: float,
    heart_support: float,
    direction: Tensor | None = None,
    reference_time: float | None = 0.0,
    parameters: ThoraxParameters | None = None,
    lung_scale: float = 1.0,
) -> MotionModel:
    """Lung and heart motion, each with its own signal, held fixed at the spine.

    ``lung_scale`` multiplies the lung (breathing) displacement; the heart motion is not scaled.
    """
    f = thorax_fields(lung, heart, spine, spacing, lung_support=lung_support,
                      heart_support=heart_support, parameters=parameters, direction=direction)
    lung_field, heart_field = (voxel_to_world(f[k], spacing, direction) for k in ("lung", "heart"))
    lung_motion = DirectionalMotion(lung_field, lung_scale, breathing, reference_time)
    heart_motion = DirectionalMotion(heart_field, 1.0, heartbeat, reference_time)
    return (lung_motion + heart_motion) * f["mobility"]


def pelvis_motion(
    ct: Tensor,
    surrogate: Tensor,
    spacing: Sequence[float],
    *,
    breathing: nn.Module,
    amplitude: float,
    direction: Tensor | None = None,
    reference_time: float | None = 0.0,
    parameters: PelvisParameters | None = None,
) -> MotionModel:
    """Breathing motion around the surrogate, held fixed at bone and distant tissue."""
    f = pelvis_fields(ct, surrogate, spacing, amplitude=amplitude, parameters=parameters)
    basis = voxel_to_world(f["direction"] * f["weight"][..., None], spacing, direction)
    return DirectionalMotion(basis, amplitude, breathing, reference_time) * f["mobility"]


def abdomen_motion(
    ct: Tensor,
    lung: Tensor,
    heart: Tensor,
    spine: Tensor,
    bowel: Tensor,
    spacing: Sequence[float],
    *,
    breathing: nn.Module,
    heartbeat: nn.Module,
    amplitude: float,
    heart_support: float,
    direction: Tensor | None = None,
    reference_time: float | None = 0.0,
    thorax_parameters: ThoraxParameters | None = None,
    lung_support: float | None = None,
    lung_scale: float = 1.0,
) -> MotionModel:
    """Thorax motion above the lung, pelvis motion below the bowel, blended between.

    ``lung_support`` (default ``amplitude``) and ``lung_scale`` are passed to :func:`thorax_motion`;
    ``amplitude`` alone drives the pelvis part.
    """
    thorax = thorax_motion(lung, heart, spine, spacing, breathing=breathing, heartbeat=heartbeat,
                           lung_support=amplitude if lung_support is None else lung_support,
                           heart_support=heart_support, direction=direction, reference_time=reference_time,
                           parameters=thorax_parameters, lung_scale=lung_scale)
    pelvis = pelvis_motion(ct, bowel, spacing, breathing=breathing, amplitude=amplitude,
                           direction=direction, reference_time=reference_time)
    weight = abdomen_weight(lung, bowel)
    return thorax * weight + pelvis * (1 - weight)
