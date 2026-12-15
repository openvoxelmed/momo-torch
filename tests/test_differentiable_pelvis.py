"""Pelvis gradients, anchored fields, fixed anatomy, fitting and checkpoints."""
from dataclasses import replace
import math

import pytest
import torch

from momo.differentiable import (
    DifferentiablePelvisMotion, FixedPelvisMotionGeometry, PelvisMotionInitialValues,
    MotionFitConfig, MotionLossWeights, anatomical_region_masks,
    fit_patient_motion, load_motion_checkpoint, save_motion_checkpoint,
)


def geometry(shape=(4, 5, 6)):
    z, y, x = torch.meshgrid(*(torch.linspace(-1, 1, n) for n in shape), indexing='ij')
    return FixedPelvisMotionGeometry(
        motion_basis=torch.stack((0.2 + 0.04*x, 0.7 + 0.05*y, 0.3 + 0.03*z), -1),
        surrogate_signed_distance=25*x,
        no_deformation_signed_distance=20*y - 15,
        spacing_xyz=torch.tensor([2., 2., 3.]), direction_lps=torch.eye(3),
    )


def test_reference_anchor_and_fixed_anatomy():
    model = DifferentiablePelvisMotion(geometry())
    assert torch.count_nonzero(model(0.5)) == 0
    assert model(torch.tensor([0.1, 0.2])).shape == (2, 4, 5, 6, 3)
    field = model(0.25)
    fixed = model.no_deformation_signed_distance >= 0
    assert fixed.any() and torch.count_nonzero(field[fixed]) == 0
    assert field[~fixed].abs().max() > 0
    assert set(anatomical_region_masks(model)) == {'whole_surrogate', 'shell', 'core', 'fixed'}


def test_every_parameter_gradient_matches_finite_difference():
    model = DifferentiablePelvisMotion(geometry()).double()
    phase = torch.tensor([0.13, 0.29, 0.68, 0.82], dtype=torch.float64, requires_grad=True)
    weights = torch.randn(model(phase).shape, dtype=torch.float64, generator=torch.Generator().manual_seed(9))
    loss = (model(phase) * weights).sum()
    loss.backward()
    assert torch.isfinite(phase.grad).all() and phase.grad.abs().max() > 0
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and parameter.grad.abs() > 1e-8, name
        original = parameter.detach().clone()
        with torch.no_grad():
            parameter.copy_(original + 1e-5)
            high = (model(phase) * weights).sum()
            parameter.copy_(original - 1e-5)
            low = (model(phase) * weights).sum()
            parameter.copy_(original)
        assert math.isclose(parameter.grad.item(), ((high-low)/2e-5).item(), rel_tol=2e-4, abs_tol=1e-5), name


def test_warp_direction_and_volume_gradient():
    g = geometry((3, 4, 9))
    basis = torch.zeros_like(g.motion_basis)
    basis[..., 0] = 1
    g = replace(g, motion_basis=basis, surrogate_signed_distance=torch.full((3,4,9), 100.),
                no_deformation_signed_distance=torch.full((3,4,9), -100.))
    model = DifferentiablePelvisMotion(g).double()
    volume = torch.arange(9, dtype=torch.float64).reshape(1,1,1,1,9).expand(1,1,3,4,9).clone().requires_grad_()
    moving = model.warp(volume, [0.25, 0.5])
    shift = model(0.25)[0,0,0,0] / model.spacing_xyz[0]
    torch.testing.assert_close(moving[0,...,3:-1], volume[0,...,3:-1] - shift)
    torch.testing.assert_close(moving[1], volume[0])
    moving[0,...,3:-1].sum().backward()
    assert model.raw_lr_amplitude.grad < 0
    assert volume.grad.abs().sum() > 0


def test_shared_fit_recovers_amplitude_and_checkpoint(tmp_path):
    g = geometry()
    known = DifferentiablePelvisMotion(g, initial=PelvisMotionInitialValues(ap_amplitude_mm=4.0))
    fitted = DifferentiablePelvisMotion(g, initial=PelvisMotionInitialValues(ap_amplitude_mm=1.0))
    for name, parameter in fitted.named_parameters():
        parameter.requires_grad_(name == 'raw_ap_amplitude')
    phases = torch.tensor([0.1, 0.25, 0.65, 0.85])
    config = MotionFitConfig(adam_steps_per_stage=(20,0,0), adam_learning_rate=0.1,
                            lbfgs_steps=25, weights=MotionLossWeights(
                                vector=1, region=0, jacobian=0, smoothness=0, folding=0, prior=0))
    result = fit_patient_motion(fitted, phases, known(phases), config=config)
    assert result.physical_parameters['ap_amplitude_mm'] == pytest.approx(4, abs=0.02)
    path = tmp_path / 'pelvis.pt'
    save_motion_checkpoint(path, fitted, result)
    restored = DifferentiablePelvisMotion(g)
    load_motion_checkpoint(path, restored)
    torch.testing.assert_close(restored(phases), fitted(phases), rtol=0, atol=0)
    with pytest.raises(ValueError, match='checkpoint settings'):
        load_motion_checkpoint(path, DifferentiablePelvisMotion(g, reference_phase=0.2))


def test_fixed_inputs_detached_and_bad_inputs_rejected():
    g = geometry()
    upstream = g.motion_basis.clone().requires_grad_()
    model = DifferentiablePelvisMotion(replace(g, motion_basis=upstream * 2))
    for _ in range(2):
        model.zero_grad()
        model(0.25).square().sum().backward()
    assert upstream.grad is None
    with pytest.raises(ValueError, match='finite'):
        PelvisMotionInitialValues(ap_amplitude_mm=float('nan'))
    with pytest.raises(ValueError, match='phases'):
        model(torch.empty(0))


def _synthetic_pelvis_images(
    sitk,
    *,
    spacing=(1.5, 2.0, 2.5),
    direction=(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0),
    origin=(10.0, -20.0, 30.0),
):
    import numpy as np

    ct_np = np.full((18, 34, 22), -1000.0, dtype=np.float32)
    ct_np[2:16, 2:32, 2:20] = 50.0
    ct_np[6:12, 14:17, 8:14] = 600.0
    surrogate_np = np.zeros((18, 34, 22), dtype=np.uint8)
    surrogate_np[6:12, 5:8, 8:14] = 2

    ct_img = sitk.GetImageFromArray(ct_np)
    surrogate_img = sitk.GetImageFromArray(surrogate_np)
    for image in (ct_img, surrogate_img):
        image.SetSpacing(spacing)
        image.SetDirection(direction)
        image.SetOrigin(origin)
    return ct_img, surrogate_img, ct_np, surrogate_np


def test_pelvis_preprocessing_rejects_mismatched_lattice():
    sitk = pytest.importorskip("SimpleITK")
    from momo.differentiable import preprocess_pelvis_geometry

    a, b = sitk.Image([3]*3, sitk.sitkFloat32), sitk.Image([3]*3, sitk.sitkUInt8)
    b.SetOrigin([1, 0, 0])
    with pytest.raises(ValueError, match='physical lattice'):
        preprocess_pelvis_geometry(a, b)

    b_spacing = sitk.Image([3]*3, sitk.sitkUInt8)
    b_spacing.SetSpacing([2, 1, 1])
    with pytest.raises(ValueError, match='physical lattice'):
        preprocess_pelvis_geometry(a, b_spacing)

    b_dir = sitk.Image([3]*3, sitk.sitkUInt8)
    b_dir.SetDirection([0, -1, 0, 1, 0, 0, 0, 0, 1])
    with pytest.raises(ValueError, match='physical lattice'):
        preprocess_pelvis_geometry(a, b_dir)

    b_size = sitk.Image([4, 3, 3], sitk.sitkUInt8)
    with pytest.raises(ValueError, match='physical lattice'):
        preprocess_pelvis_geometry(a, b_size)

    with pytest.raises(ValueError, match='3D'):
        preprocess_pelvis_geometry(sitk.Image([3, 3], sitk.sitkFloat32), sitk.Image([3, 3], sitk.sitkUInt8))

    with pytest.raises(ValueError, match='empty'):
        preprocess_pelvis_geometry(a, sitk.Image([3]*3, sitk.sitkUInt8))


def test_pelvis_preprocessing_cpu_preserves_units_directions_and_full_distances():
    sitk = pytest.importorskip("SimpleITK")
    from momo.differentiable import preprocess_pelvis_geometry
    from momo.heuristics import PelvisParameters, pelvis_anatomy

    spacing = (1.5, 2.0, 2.5)
    direction = (0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
    ct_img, surrogate_img, ct_np, surrogate_np = _synthetic_pelvis_images(
        sitk, spacing=spacing, direction=direction
    )
    g = preprocess_pelvis_geometry(ct_img, surrogate_img)
    raw = pelvis_anatomy(torch.from_numpy(ct_np), torch.from_numpy(surrogate_np != 0), spacing)
    direction_matrix = torch.tensor(direction, dtype=torch.float32).reshape(3, 3)

    assert g.spatial_shape == (18, 34, 22)
    torch.testing.assert_close(g.spacing_xyz, torch.tensor(spacing, dtype=torch.float32))
    torch.testing.assert_close(g.direction_lps, direction_matrix)
    torch.testing.assert_close(g.motion_basis, raw['direction'] @ direction_matrix.T)
    # Image +y rotates to world -x without multiplying by spacing.
    torch.testing.assert_close(
        g.motion_basis[9, 5, 11], torch.tensor([-1.0, 0.0, 0.0]), atol=1e-4, rtol=0
    )
    torch.testing.assert_close(g.surrogate_signed_distance, raw['surrogate_signed_distance'], atol=0, rtol=0)
    torch.testing.assert_close(
        g.no_deformation_signed_distance, raw['no_deformation_signed_distance'], atol=0, rtol=0
    )
    assert g.surrogate_signed_distance[0, 33, 21] == pytest.approx(
        -math.sqrt((6 * 2.5) ** 2 + (26 * 2.0) ** 2 + (8 * 1.5) ** 2), abs=1e-4
    )
    assert g.no_deformation_signed_distance.min() < -30.0

    # Custom PelvisParameters are forwarded to pelvis_anatomy.
    custom = preprocess_pelvis_geometry(
        ct_img, surrogate_img,
        parameters=PelvisParameters(distant_threshold=26.0, distant_margin=4.0),
    )
    assert g.no_deformation_signed_distance[9, 26, 11] < 0
    assert custom.no_deformation_signed_distance[9, 26, 11] >= 0

    # End-to-end differentiable model execution and warp gradients on CPU.
    model = DifferentiablePelvisMotion(g)
    assert torch.count_nonzero(model(0.5)) == 0
    field = model(0.25)
    fixed = g.no_deformation_signed_distance >= 0
    assert fixed.any() and torch.count_nonzero(field[fixed]) == 0
    assert field[9, 5, 11, 0] < -0.5 and field[9, 5, 11, 1:].abs().max() < 1e-4

    reference = torch.from_numpy(ct_np)[None, None]
    warped = model.warp(reference, [0.25, 0.5])
    assert warped.shape == (2, 1, 18, 34, 22)
    # Float32 grid normalization introduces sub-milli-HU error at sharp edges.
    torch.testing.assert_close(warped[1], reference[0], atol=1e-3, rtol=0)
    warped.square().mean().backward()
    assert torch.isfinite(model.raw_lr_amplitude.grad) and model.raw_lr_amplitude.grad.abs() > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_gpu_matches_cpu():
    model = DifferentiablePelvisMotion(geometry())
    expected = model(0.2).detach()
    model.cuda()
    torch.testing.assert_close(model(0.2).cpu(), expected)
    model(0.2).square().mean().backward()
    assert torch.isfinite(model.raw_ap_amplitude.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable')
def test_pelvis_preprocessing_gpu_matches_cpu():
    sitk = pytest.importorskip("SimpleITK")
    from momo.differentiable import preprocess_pelvis_geometry

    ct_img, surrogate_img, _, _ = _synthetic_pelvis_images(sitk)
    cpu_geometry = preprocess_pelvis_geometry(ct_img, surrogate_img, device='cpu')
    gpu_geometry = preprocess_pelvis_geometry(ct_img, surrogate_img, device='cuda')
    for name in vars(cpu_geometry):
        torch.testing.assert_close(
            getattr(gpu_geometry, name).cpu(), getattr(cpu_geometry, name), atol=1e-5, rtol=1e-5
        )
    cpu_model = DifferentiablePelvisMotion(cpu_geometry)
    gpu_model = DifferentiablePelvisMotion(gpu_geometry)
    torch.testing.assert_close(gpu_model(0.25).cpu(), cpu_model(0.25), atol=1e-5, rtol=1e-5)


def test_pelvis_geometry_matches_pre_migration_reference():
    """Frozen samples from 7984bf7, with anisotropic spacing and a 90° rotation."""
    sitk = pytest.importorskip("SimpleITK")
    from momo import preprocess_pelvis_geometry

    z, y, x = torch.meshgrid(torch.arange(32), torch.arange(48), torch.arange(48), indexing="ij")
    body = (z - 16)**2 / 14**2 + (y - 24)**2 / 20**2 + (x - 24)**2 / 20**2 < 1
    bone = (z - 16)**2 + (y - 31)**2 + (x - 24)**2 <= 9
    surrogate = (z - 16)**2 + (y - 18)**2 + (x - 24)**2 <= 25
    ct = sitk.GetImageFromArray(torch.where(bone, 850., torch.where(body, 40., -1000.)).numpy())
    ct.SetSpacing((1., 1.5, 2.))
    ct.SetDirection((0., -1., 0., 1., 0., 0., 0., 0., 1.))
    mask = sitk.GetImageFromArray(surrogate.byte().numpy())
    mask.CopyInformation(ct)
    actual = preprocess_pelvis_geometry(ct, mask)
    idx = ([16,16,16,12,16,16], [8,18,31,11,14,18], [24,24,24,24,12,35])
    expected = torch.tensor([
        [-.87661, 0, 0], [-.024292, 0, 0], [0, 0, 0],
        [-.53142, 0, .21671], [-.17665, .33105, 0], [-.048738, -.18180, 0],
    ])
    torch.testing.assert_close(actual.motion_basis[idx].cpu(), expected, atol=5e-4, rtol=0)
    for distance, samples in [
        (actual.surrogate_signed_distance, [-7.5, 4., -12., -4.9244, -8.1394, -6.]),
        (actual.no_deformation_signed_distance, [-24., -9., 7.433, -21.0772, -18.7949, -13.2004]),
    ]:
        torch.testing.assert_close(distance[idx].cpu(), torch.tensor(samples), atol=1e-4, rtol=0)
