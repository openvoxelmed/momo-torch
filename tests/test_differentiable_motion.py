"""Validation gates for the differentiable thorax/abdomen motion model."""

from __future__ import annotations

import math
import subprocess
import sys
from dataclasses import replace

import pytest
import torch

from momo.differentiable_motion import (
    DifferentiableThoraxAbdomenMotion,
    FixedMotionGeometry,
    MotionModelInitialValues,
    preprocess_fixed_geometry,
)
from momo.field_operations import (
    compose_displacements,
    displacement_gradient,
    invert_displacement,
    jacobian_determinant,
    warp_volume,
)
from momo.motion_fitting import (
    MotionFitConfig,
    MotionLossWeights,
    anatomical_region_masks,
    fit_patient_motion,
    load_motion_checkpoint,
    save_motion_checkpoint,
)
from momo.motion_population import GaussianMotionPopulation


def _geometry(shape: tuple[int, int, int] = (5, 6, 7)) -> FixedMotionGeometry:
    depth, height, width = shape
    z = torch.linspace(-12, 12, depth)[:, None, None].expand(shape)
    x = torch.linspace(-1, 1, width)[None, None, :].expand(shape)
    lung_basis = torch.stack(
        (0.3 + 0.1 * x, -0.5 * torch.ones(shape), 0.8 + 0.1 * x), dim=-1
    )
    heart_basis = torch.stack(
        (0.2 * torch.ones(shape), 0.1 * torch.ones(shape), -0.1 * torch.ones(shape)),
        dim=-1,
    )
    abdomen_basis = torch.stack(
        (0.1 * torch.ones(shape), 0.8 * torch.ones(shape), 0.2 * torch.ones(shape)),
        dim=-1,
    )
    return FixedMotionGeometry(
        lung_basis=lung_basis,
        heart_basis=heart_basis,
        abdomen_basis=abdomen_basis,
        lung_signed_distance=torch.full(shape, 8.0),
        heart_signed_distance=torch.full(shape, 3.0),
        abdomen_signed_distance=torch.full(shape, 8.0),
        bone_signed_distance=torch.full(shape, -15.0),
        inferior_coordinate_mm=z,
        spacing_xyz=torch.tensor((1.2, 1.5, 2.0)),
        direction_lps=torch.eye(3),
    )


def test_pull_warp_component_order_units_and_sign() -> None:
    source = (
        torch.arange(5, dtype=torch.float32)
        .reshape(1, 1, 1, 1, 5)
        .expand(1, 1, 2, 3, 5)
    )
    displacement = torch.zeros(1, 2, 3, 5, 3)
    displacement[..., 0] = 2.0
    warped = warp_volume(source, displacement, (2.0, 3.0, 4.0), torch.eye(3))
    assert torch.equal(warped[..., :-1], source[..., 1:])
    assert torch.equal(warped[..., -1], source[..., -1])


def test_world_direction_is_respected_by_sampling() -> None:
    source = (
        torch.arange(5, dtype=torch.float32)
        .reshape(1, 1, 1, 1, 5)
        .expand(1, 1, 2, 3, 5)
    )
    direction = torch.tensor(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    displacement = torch.zeros(1, 2, 3, 5, 3)
    # One +x image-index step maps to +world-y under this direction matrix.
    displacement[..., 1] = 2.0
    warped = warp_volume(source, displacement, (2.0, 3.0, 4.0), direction)
    assert torch.equal(warped[..., :-1], source[..., 1:])


def test_composition_and_physical_jacobian() -> None:
    shape = (4, 5, 6)
    spacing = torch.tensor((1.3, 1.7, 2.1))
    direction = torch.tensor(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    first = torch.zeros(*shape, 3)
    second = torch.zeros_like(first)
    first[..., 0] = 1.3
    second[..., 1] = -0.7
    assert torch.allclose(
        compose_displacements(first, second, spacing, direction), first + second
    )

    z, y, x = torch.meshgrid(
        torch.arange(shape[0]),
        torch.arange(shape[1]),
        torch.arange(shape[2]),
        indexing="ij",
    )
    image_coordinates = torch.stack((x, y, z), dim=-1).float() * spacing
    world_coordinates = image_coordinates @ direction.T
    affine = torch.tensor(((0.04, 0.01, 0.0), (0.0, -0.03, 0.02), (0.01, 0.0, 0.05)))
    field = world_coordinates @ affine.T
    gradient = displacement_gradient(field, spacing, direction)
    assert torch.allclose(gradient, affine.expand_as(gradient), atol=2e-6)
    expected = torch.linalg.det(torch.eye(3) + affine)
    assert torch.allclose(
        jacobian_determinant(field, spacing, direction), expected, atol=2e-6
    )


def test_reference_field_is_exactly_zero_and_regions_are_available() -> None:
    model = DifferentiableThoraxAbdomenMotion(_geometry())
    assert torch.equal(
        model(torch.tensor(0.5)), torch.zeros_like(model(torch.tensor(0.5)))
    )
    regions = anatomical_region_masks(model, shell_width_mm=5, diaphragm_width_mm=8)
    assert set(regions) == {
        "whole_lung",
        "left_lung",
        "right_lung",
        "superior_third",
        "middle_third",
        "inferior_third",
        "diaphragm_band",
        "shell",
        "core",
    }
    assert all(mask.dtype == torch.bool for mask in regions.values())


def test_legacy_voxel_fields_are_converted_with_explicit_amplitude() -> None:
    shape = (2, 2, 2)
    legacy = torch.zeros(*shape, 3)
    legacy[..., 0] = 2.0
    geometry = FixedMotionGeometry.from_legacy_voxel_bases(
        lung_basis=legacy,
        heart_basis=legacy,
        abdomen_basis=legacy,
        lung_reference_amplitude_mm=4.0,
        heart_reference_amplitude_mm=4.0,
        abdomen_reference_amplitude_mm=4.0,
        spacing_xyz=torch.tensor((2.0, 1.0, 1.0)),
        direction_lps=torch.eye(3),
        lung_signed_distance=torch.ones(shape),
        heart_signed_distance=torch.ones(shape),
        abdomen_signed_distance=torch.ones(shape),
        bone_signed_distance=-torch.ones(shape),
        inferior_coordinate_mm=torch.zeros(shape),
    )
    assert torch.allclose(geometry.lung_basis[..., 0], torch.ones(shape))


def test_fixed_geometry_preprocessing_uses_physical_mask_metadata() -> None:
    sitk = pytest.importorskip("SimpleITK")

    volume = sitk.Image((4, 4, 4), sitk.sitkFloat32)
    volume.SetSpacing((1.0, 1.5, 2.0))
    arrays = {}
    for name, z_index in {
        "lung": 3,
        "spine": 2,
        "heart": 3,
        "aorta": 2,
        "bowel": 0,
    }.items():
        array = torch.zeros(4, 4, 4, dtype=torch.uint8)
        array[z_index, 1:3, 1:3] = 1
        image = sitk.GetImageFromArray(array.numpy())
        image.CopyInformation(volume)
        arrays[name] = image
    bases = torch.zeros(4, 4, 4, 3)
    geometry = preprocess_fixed_geometry(
        volume,
        arrays,
        lung_basis=bases,
        heart_basis=bases,
        abdomen_basis=bases,
    )
    assert geometry.spatial_shape == (4, 4, 4)
    assert geometry.lung_signed_distance[3, 1, 1] >= 0
    assert geometry.lung_signed_distance[0, 0, 0] < 0
    assert (
        geometry.inferior_coordinate_mm[0].mean()
        > geometry.inferior_coordinate_mm[3].mean()
    )


def test_thorax_preprocessing_does_not_require_bowel() -> None:
    sitk = pytest.importorskip("SimpleITK")

    volume = sitk.Image((4, 4, 4), sitk.sitkFloat32)
    mask = sitk.Image((4, 4, 4), sitk.sitkUInt8)
    mask[1, 1, 1] = 1
    masks = {name: mask for name in ("lung", "heart", "aorta", "spine")}
    basis = torch.zeros(4, 4, 4, 3)
    geometry = preprocess_fixed_geometry(
        volume, masks, lung_basis=basis, heart_basis=basis
    )
    assert torch.count_nonzero(geometry.abdomen_basis) == 0
    assert torch.all(geometry.abdomen_signed_distance < 0)


def test_autograd_matches_finite_difference_for_every_continuous_parameter() -> None:
    torch.manual_seed(3)
    model = DifferentiableThoraxAbdomenMotion(_geometry(shape=(3, 4, 5))).double()
    phases = torch.tensor((0.08, 0.27, 0.71, 0.91), dtype=torch.float64)
    weights = torch.randn_like(model(phases))
    loss = (model(phases) * weights).mean()
    loss.backward()

    epsilon = 1e-5
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        flat_parameter = parameter.reshape(-1)
        flat_gradient = parameter.grad.reshape(-1)
        for index in range(flat_parameter.numel()):
            original = float(flat_parameter[index].detach())
            with torch.no_grad():
                flat_parameter[index] = original + epsilon
                high = float((model(phases) * weights).mean())
                flat_parameter[index] = original - epsilon
                low = float((model(phases) * weights).mean())
                flat_parameter[index] = original
            finite_difference = (high - low) / (2 * epsilon)
            assert math.isclose(
                float(flat_gradient[index]),
                finite_difference,
                rel_tol=3e-3,
                abs_tol=3e-5,
            ), f"gradient mismatch for {name}[{index}]"


def test_lung_motion_decays_toward_the_apex() -> None:
    model = DifferentiableThoraxAbdomenMotion(_geometry(), enable_abdomen=False)
    with torch.no_grad():
        model.raw_lung_apex_decay.fill_(20.0)  # decay ~1: the apex does not move
    lung = model.spatial_bases()["si"][..., 2]
    # inferior_coordinate_mm runs from -12 (slice 0, apex) to +12 (last slice, base).
    assert lung[0].abs().max() < 1e-6
    assert lung[-1].abs().min() > 0


def _trend_change(sliding: float):
    geometry = _geometry()
    # Lung surface between x index 2 and 3, outward normal along +x (LR).
    x_index = torch.arange(7.0)
    geometry.lung_signed_distance[:] = 4 - 2 * x_index
    geometry.heart_signed_distance[:] = -20.0
    model = DifferentiableThoraxAbdomenMotion(
        geometry, enable_abdomen=False, initial=MotionModelInitialValues(sliding=sliding)
    )
    before = model.spatial_bases()
    with torch.no_grad():
        model.raw_lung_trend.fill_(1.0)
    after = model.spatial_bases()
    return model, after["si"][..., 2] - before["si"][..., 2], after["lr"][..., 0] - before["lr"][..., 0]


def test_by_default_the_learned_trend_moves_the_chest_wall() -> None:
    model, si_trend, _ = _trend_change(0.0)
    assert si_trend[..., :2].abs().min() > 1e-3  # inside
    assert si_trend[..., 5:].abs().min() > 1e-3  # outside: ribs follow the lung
    assert float(model.physical_parameters()["lung_sliding"].detach()) < 2e-3


def test_sliding_is_learnable_from_the_chest_wall_motion() -> None:
    model, _, _ = _trend_change(0.5)
    with torch.no_grad():
        model.raw_lung_trend.fill_(1.0)
    model(0.2)[..., 5:, 2].square().sum().backward()  # penalize SI motion outside the lung
    assert model.raw_sliding.grad is not None and model.raw_sliding.grad < 0  # more sliding lowers it
    frozen = DifferentiableThoraxAbdomenMotion(_geometry(), learn_sliding=False)
    assert not frozen.raw_sliding.requires_grad


def test_old_checkpoints_without_sliding_load_as_sliding(tmp_path) -> None:
    geometry = _geometry((2, 3, 4))
    model = DifferentiableThoraxAbdomenMotion(geometry)
    phases = torch.tensor([0.2, 0.7])
    result = fit_patient_motion(
        model, phases, model(phases),
        config=MotionFitConfig(adam_steps_per_stage=(0, 0, 0), lbfgs_steps=0),
    )
    path = tmp_path / "motion.pt"
    save_motion_checkpoint(path, model, result)
    payload = torch.load(path, weights_only=True)
    del payload["model_state_dict"]["raw_sliding"]
    torch.save(payload, path)
    restored = DifferentiableThoraxAbdomenMotion(geometry)
    load_motion_checkpoint(path, restored)
    assert float(restored.physical_parameters()["lung_sliding"].detach()) > 0.999


def test_sliding_lung_trend_keeps_only_its_normal_push_outside_the_lung() -> None:
    geometry = _geometry()
    # Lung surface between x index 2 and 3, outward normal along +x (LR).
    x_index = torch.arange(7.0)
    geometry.lung_signed_distance[:] = 4 - 2 * x_index
    geometry.heart_signed_distance[:] = -20.0
    model = DifferentiableThoraxAbdomenMotion(geometry, enable_abdomen=False)
    with torch.no_grad():
        model.raw_sliding.fill_(30.0)  # fully sliding
    before = model.spatial_bases()
    with torch.no_grad():
        model.raw_lung_trend.fill_(1.0)
    after = model.spatial_bases()
    si_trend = after["si"][..., 2] - before["si"][..., 2]
    lr_trend = after["lr"][..., 0] - before["lr"][..., 0]
    assert si_trend[..., :2].abs().min() > 1e-3  # inside: full trend
    assert si_trend[..., 5:].abs().max() < 1e-6  # outside: no SI drag
    assert lr_trend[..., 5:].abs().min() > 1e-3  # outside: the push along the normal remains


def test_synthetic_si_amplitude_recovery_without_folding(tmp_path) -> None:
    geometry = _geometry(shape=(4, 4, 4))
    target_model = DifferentiableThoraxAbdomenMotion(
        geometry,
        initial=MotionModelInitialValues(si_amplitude_mm=7.0),
        enable_heart=False,
    )
    fitted_model = DifferentiableThoraxAbdomenMotion(
        geometry,
        initial=MotionModelInitialValues(si_amplitude_mm=3.0),
        enable_heart=False,
    )
    for name, parameter in target_model.named_parameters():
        if name != "raw_si_amplitude":
            parameter.requires_grad_(False)
    for name, parameter in fitted_model.named_parameters():
        if name != "raw_si_amplitude":
            parameter.requires_grad_(False)
    phases = torch.tensor((0.0, 0.2, 0.4, 0.6, 0.8))
    with torch.no_grad():
        targets = target_model(phases)
    config = MotionFitConfig(
        adam_steps_per_stage=(20, 0, 0),
        adam_learning_rate=0.1,
        lbfgs_steps=20,
        weights=MotionLossWeights(
            vector=1.0, region=0.0, jacobian=0.0, smoothness=0.0, folding=0.0, prior=0.0
        ),
    )
    result = fit_patient_motion(fitted_model, phases, targets, config=config)
    recovered = float(result.physical_parameters["si_amplitude_mm"])
    assert recovered == pytest.approx(7.0, abs=0.05)
    determinants = jacobian_determinant(
        result.predicted_fields, fitted_model.spacing_xyz, fitted_model.direction_lps
    )
    assert determinants.min() > 0
    checkpoint = tmp_path / "motion.pt"
    save_motion_checkpoint(
        checkpoint, fitted_model, result, metadata={"patient": "synthetic"}
    )
    restored_model = DifferentiableThoraxAbdomenMotion(geometry, enable_heart=False)
    payload = load_motion_checkpoint(checkpoint, restored_model)
    assert payload["metadata"] == {"patient": "synthetic"}
    assert torch.equal(restored_model(phases), fitted_model(phases))


def test_population_preserves_correlation_bounds_and_round_trips(tmp_path) -> None:
    records = [
        {"si_amplitude_mm": float(value), "abdomen_phase_cycles": float(value) / 100}
        for value in (4, 6, 8, 10)
    ]
    population = GaussianMotionPopulation.fit(
        records,
        physical_bounds={
            "si_amplitude_mm": (2, 12),
            "abdomen_phase_cycles": (-0.2, 0.2),
        },
    )
    samples = population.sample(1000, generator=torch.Generator().manual_seed(4))
    si_index = population.parameter_names.index("si_amplitude_mm")
    phase_index = population.parameter_names.index("abdomen_phase_cycles")
    assert torch.corrcoef(samples[:, (si_index, phase_index)].T)[0, 1] > 0.95
    assert samples[:, si_index].min() >= 2
    assert samples[:, si_index].max() <= 12
    path = tmp_path / "population.json"
    population.save_json(path)
    restored = GaussianMotionPopulation.load_json(path)
    assert restored.parameter_names == population.parameter_names
    assert torch.equal(restored.mean, population.mean)


def test_warp_volume_matches_analytic_trilinear_interpolation_and_padding() -> None:
    shape = (5, 6, 7)
    spacing = torch.tensor((1.5, 2.0, 2.5))
    direction = torch.tensor(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    z, y, x = torch.meshgrid(
        *(torch.arange(n, dtype=torch.float32) for n in shape), indexing="ij"
    )
    # A trilinear polynomial is interpolated exactly by trilinear sampling in the interior.
    def poly(xi, yi, zi):
        return 3.0 * xi - 2.0 * yi + 5.0 * zi + 0.5 * xi * yi - 0.25 * yi * zi + 1.0
    volume = poly(x, y, z)
    voxel_shift = torch.tensor((0.25, -0.125, 0.5))
    world_shift = (voxel_shift * spacing) @ direction.T
    field = world_shift.reshape(1, 1, 1, 1, 3).expand(1, *shape, 3)

    warped = warp_volume(volume[None, None], field, spacing, direction)[0, 0]
    expected = poly(x + voxel_shift[0], y + voxel_shift[1], z + voxel_shift[2])
    torch.testing.assert_close(warped[1:-1, 1:-1, 1:-1], expected[1:-1, 1:-1, 1:-1], atol=1e-5, rtol=0)

    large_shift = torch.tensor((100.0, 0.0, 0.0)).reshape(1, 1, 1, 1, 3).expand(1, *shape, 3)
    zeros_padded = warp_volume(volume[None, None], large_shift, spacing, direction, padding_mode="zeros")
    assert torch.count_nonzero(zeros_padded) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_warp_and_invert_gpu_matches_cpu() -> None:
    shape = (5, 6, 7)
    spacing = torch.tensor((1.5, 2.0, 2.5))
    direction = torch.tensor(((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)))
    generator = torch.Generator().manual_seed(7)
    volume = torch.randn((1, 1, *shape), generator=generator)
    field = 0.2 * torch.randn((1, *shape, 3), generator=generator)

    cpu_inv = invert_displacement(field, spacing, direction, iterations=10)
    gpu_inv = invert_displacement(field.cuda(), spacing.cuda(), direction.cuda(), iterations=10)
    torch.testing.assert_close(gpu_inv.cpu(), cpu_inv, atol=1e-5, rtol=1e-5)

    cpu_warp = warp_volume(volume, cpu_inv, spacing, direction)
    gpu_warp = warp_volume(volume.cuda(), gpu_inv, spacing.cuda(), direction.cuda())
    torch.testing.assert_close(gpu_warp.cpu(), cpu_warp, atol=1e-5, rtol=1e-5)


def test_public_motion_import_does_not_load_simulation_dependencies() -> None:
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from momo.differentiable import (
    DifferentiablePelvisMotion,
    DifferentiableThoraxAbdomenMotion,
    preprocess_pelvis_geometry,
)
assert not {'cupy', 'itk', 'SimpleITK'} & sys.modules.keys()
""",
        ],
        check=True,
    )


def test_inverse_spatially_varying_field_and_gradient() -> None:
    x = torch.arange(9, dtype=torch.float64).reshape(1, 1, 9)
    basis = torch.zeros(2, 3, 9, 3, dtype=torch.float64)
    basis[..., 0] = x
    scale = torch.tensor(0.15, dtype=torch.float64, requires_grad=True)
    forward = scale * basis
    inverse = invert_displacement(forward, (1, 1, 1), torch.eye(3), iterations=20)
    expected = -scale / (1 + scale) * basis
    assert torch.allclose(inverse, expected, atol=1e-10)
    assert torch.allclose(
        compose_displacements(inverse, forward, (1, 1, 1), torch.eye(3)),
        torch.zeros_like(forward),
        atol=1e-10,
    )
    derivative = torch.autograd.grad(inverse[..., 0].sum(), scale)[0]
    assert torch.allclose(derivative, -basis[..., 0].sum() / (1 + scale).square())


def test_model_warp_translation_sign_batch_and_amplitude_gradient() -> None:
    geometry = _geometry((3, 4, 9))
    basis = torch.zeros_like(geometry.lung_basis)
    basis[..., 0] = 1
    geometry = replace(
        geometry,
        lung_basis=basis,
        heart_basis=torch.zeros_like(basis),
        abdomen_basis=torch.zeros_like(basis),
        inferior_coordinate_mm=torch.full((3, 4, 9), -100.0),
    )
    model = DifferentiableThoraxAbdomenMotion(geometry, enable_heart=False).double()
    source = (
        torch.arange(9, dtype=torch.float64)
        .reshape(1, 1, 1, 1, 9)
        .expand(1, 1, 3, 4, 9)
    )
    phases = torch.tensor([0.25, 0.5], dtype=torch.float64)
    warped = model.warp(source, phases)
    assert warped.shape == (2, 1, 3, 4, 9)
    assert torch.allclose(warped[1], source[0])
    shift = model(phases)[0, 0, 0, 0, 0] / model.spacing_xyz[0]
    assert torch.allclose(warped[0, ..., 3:-1], source[0, ..., 3:-1] - shift)
    loss = warped[0, ..., 3:-1].mean()
    loss.backward()
    analytic = model.raw_lr_amplitude.grad.clone()
    original = model.raw_lr_amplitude.detach().clone()
    epsilon = 1e-5
    with torch.no_grad():
        model.raw_lr_amplitude.copy_(original + epsilon)
        high = model.warp(source, phases)[0, ..., 3:-1].mean()
        model.raw_lr_amplitude.copy_(original - epsilon)
        low = model.warp(source, phases)[0, ..., 3:-1].mean()
        model.raw_lr_amplitude.copy_(original)
    assert analytic.abs() > 0
    assert torch.allclose(analytic, (high - low) / (2 * epsilon), atol=1e-6)


def test_fixed_geometry_does_not_retain_autograd_graph() -> None:
    geometry = _geometry((2, 3, 4))
    upstream = torch.ones_like(geometry.lung_basis, requires_grad=True)
    model = DifferentiableThoraxAbdomenMotion(
        replace(geometry, lung_basis=upstream * 2)
    )
    for _ in range(2):
        model.zero_grad()
        model(0.2).square().mean().backward()
    assert upstream.grad is None
    assert all(not buffer.requires_grad for buffer in model.buffers())


@pytest.mark.parametrize(
    "settings",
    [{"reference_phase": 0.2}, {"enable_heart": False}, {"enable_abdomen": False}],
)
def test_checkpoint_rejects_incompatible_behavior(tmp_path, settings) -> None:
    geometry = _geometry((2, 3, 4))
    model = DifferentiableThoraxAbdomenMotion(geometry, **settings)
    phases = torch.tensor([0.2, 0.7])
    result = fit_patient_motion(
        model,
        phases,
        model(phases),
        config=MotionFitConfig(adam_steps_per_stage=(0, 0, 0), lbfgs_steps=0),
    )
    path = tmp_path / "motion.pt"
    save_motion_checkpoint(path, model, result)
    with pytest.raises(ValueError, match="checkpoint settings"):
        load_motion_checkpoint(path, DifferentiableThoraxAbdomenMotion(geometry))
    restored = DifferentiableThoraxAbdomenMotion(geometry, **settings)
    load_motion_checkpoint(path, restored)
    assert torch.equal(restored(phases), model(phases))


def test_fitting_detaches_generated_targets() -> None:
    model = DifferentiableThoraxAbdomenMotion(_geometry((2, 3, 4)))
    phases = torch.tensor([0.2, 0.7], requires_grad=True)
    targets = model(phases)
    result = fit_patient_motion(
        model,
        phases,
        targets,
        config=MotionFitConfig(adam_steps_per_stage=(2, 0, 0), lbfgs_steps=0),
    )
    assert len(result.losses) == 2
    assert phases.grad is None


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_invalid_initial_amplitude_is_rejected(value) -> None:
    with pytest.raises(ValueError, match="si_amplitude_mm"):
        MotionModelInitialValues(si_amplitude_mm=value)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_geometry_on_cuda_and_cpu_have_matching_outputs() -> None:
    geometry = _geometry((2, 3, 4))
    gpu_geometry = replace(
        geometry, **{name: value.cuda() for name, value in vars(geometry).items()}
    )
    cpu_model = DifferentiableThoraxAbdomenMotion(geometry)
    gpu_model = DifferentiableThoraxAbdomenMotion(gpu_geometry)
    assert torch.allclose(cpu_model(0.2), gpu_model(0.2).cpu(), atol=1e-5)
    gpu_model(0.2).square().mean().backward()


def test_thorax_only_mode_ignores_abdominal_geometry_and_freezes_parameters() -> None:
    geometry = _geometry((2, 3, 4))
    changed_geometry = replace(
        geometry,
        inferior_coordinate_mm=geometry.inferior_coordinate_mm + 1000,
        abdomen_basis=geometry.abdomen_basis * 100,
    )
    model = DifferentiableThoraxAbdomenMotion(geometry, enable_abdomen=False)
    other = DifferentiableThoraxAbdomenMotion(changed_geometry, enable_abdomen=False)
    assert torch.equal(model(0.25), other(0.25))
    assert torch.count_nonzero(model.spatial_bases()["abdomen"]) == 0
    model(0.25).square().mean().backward()
    for name, parameter in model.named_parameters():
        if "abdomen" in name or "transition" in name:
            assert not parameter.requires_grad
            assert parameter.grad is None
    assert model.raw_si_amplitude.grad.abs() > 0
