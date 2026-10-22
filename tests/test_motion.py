"""Tests for the composable time-driven motion models."""

import pytest
import torch

from momo import CompositeMotion, DirectionalMotion, Periodic, WeightedMotion


def _direction(seed: int = 0) -> torch.Tensor:
    return torch.randn(4, 5, 6, 3, generator=torch.Generator().manual_seed(seed))


def test_field_is_zero_at_reference_time() -> None:
    motion = DirectionalMotion(_direction(), 10.0, Periodic(4.0), reference_time=1.3)
    assert torch.allclose(motion(1.3), torch.zeros(4, 5, 6, 3), atol=1e-6)


def test_field_repeats_with_the_period() -> None:
    motion = DirectionalMotion(_direction(), 10.0, Periodic(4.0, phase=0.2))
    t = torch.tensor([0.3, 1.7])
    assert torch.allclose(motion(t), motion(t + 4.0), atol=1e-4)


def test_scalar_and_vector_time_shapes() -> None:
    motion = DirectionalMotion(_direction(), 10.0, Periodic(4.0))
    assert motion(0.5).shape == (4, 5, 6, 3)
    assert motion(torch.linspace(0, 4, 7)).shape == (7, 4, 5, 6, 3)


def test_per_axis_amplitude_scales_world_components() -> None:
    direction = torch.ones(2, 2, 2, 3)
    motion = DirectionalMotion(direction, (2.0, 4.0, 10.0), Periodic(4.0))
    field = motion(1.0)  # sin(pi/2) - sin(0) = 1
    assert torch.allclose(field[0, 0, 0], torch.tensor([2.0, 4.0, 10.0]))


def test_composite_sums_models_and_flattens() -> None:
    lung = DirectionalMotion(_direction(0), (2.0, 4.0, 10.0), Periodic(4.0))
    heart = DirectionalMotion(_direction(1), 1.0, Periodic(0.8))
    drift = DirectionalMotion(_direction(2), 0.5, Periodic(60.0))
    combined = lung + heart + drift
    t = torch.tensor([0.1, 2.2])
    assert isinstance(combined, CompositeMotion) and len(combined.models) == 3
    assert torch.allclose(combined(t), lung(t) + heart(t) + drift(t))


def test_shared_signal_is_one_set_of_parameters() -> None:
    breathing = Periodic(4.0)
    lung = DirectionalMotion(_direction(0), 10.0, breathing)
    abdomen = DirectionalMotion(_direction(1), 5.0, breathing)
    assert len(list((lung + abdomen).parameters())) == 4  # two amplitudes, period, phase


def test_gradients_reach_amplitude_and_signal() -> None:
    motion = DirectionalMotion(_direction(), 10.0, Periodic(4.0, phase=0.1))
    motion(torch.tensor([0.7, 1.9])).square().sum().backward()
    for parameter in (motion.amplitude_mm, motion.signal.period_s, motion.signal.phase):
        assert parameter.grad is not None and parameter.grad.abs() > 0


@pytest.mark.parametrize("shape", [(4, 5, 6), (4, 5, 6, 2)])
def test_rejects_invalid_direction(shape: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        DirectionalMotion(torch.zeros(shape), 1.0, Periodic(4.0))


def test_rejects_invalid_amplitude_and_period() -> None:
    with pytest.raises(ValueError):
        DirectionalMotion(_direction(), (1.0, 2.0), Periodic(4.0))
    with pytest.raises(ValueError):
        Periodic(0.0)


def test_weighted_motion_scales_voxelwise_and_blends() -> None:
    lung = DirectionalMotion(_direction(0), 2.0, Periodic(4.0))
    pelvis = DirectionalMotion(_direction(1), 3.0, Periodic(4.0))
    weight = torch.rand(4, 1, 1, generator=torch.Generator().manual_seed(3))
    blended = lung * weight + pelvis * (1 - weight)
    t = torch.tensor([0.4, 2.5])
    expected = lung(t) * weight[..., None] + pelvis(t) * (1 - weight[..., None])
    assert isinstance(blended, CompositeMotion) and isinstance(blended.models[0], WeightedMotion)
    assert torch.allclose(blended(t), expected)


def test_without_reference_time_the_field_follows_the_signal() -> None:
    motion = DirectionalMotion(_direction(), 2.0, Periodic(4.0, phase=0.1), reference_time=None)
    t = torch.tensor([0.0, 1.3])
    state = torch.sin(2 * torch.pi * (t / 4.0 + 0.1))
    assert torch.allclose(motion(t), state[:, None, None, None, None] * 2.0 * _direction(), atol=1e-6)
