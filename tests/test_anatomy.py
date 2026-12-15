"""Tests for the torch morphology and direction propagation primitives."""

import itertools

import pytest
import torch

from momo import anatomy


def _blob(shape=(6, 7, 8), seed=0) -> torch.Tensor:
    noise = torch.rand(shape, generator=torch.Generator().manual_seed(seed))
    smooth = torch.nn.functional.avg_pool3d(noise[None, None], 3, 1, 1, count_include_pad=False)[0, 0]
    return smooth > 0.5


@pytest.mark.parametrize("spacing", [(1.0, 1.0, 1.0), (2.0, 2.0, 2.0), (0.8, 1.0, 2.5)])
def test_distance_transform_is_exact(spacing: tuple[float, float, float]) -> None:
    mask = _blob()
    points = torch.tensor(list(itertools.product(*map(range, mask.shape))), dtype=torch.float64)
    points = points * torch.tensor(spacing[::-1], dtype=torch.float64)
    background = points[~mask.flatten()]
    expected = torch.cdist(points, background).amin(1).reshape(mask.shape)
    assert torch.allclose(anatomy.distance_transform(mask, spacing).double(), expected, atol=1e-5)


def test_distance_transform_needs_background() -> None:
    with pytest.raises(ValueError):
        anatomy.distance_transform(torch.ones(3, 3, 3, dtype=torch.bool))


def test_erosion_repeats_the_edge() -> None:
    mask = torch.ones(4, 5, 6, dtype=torch.bool)
    assert anatomy.erode(mask).all()
    mask[2, 2, 3] = False
    assert anatomy.erode(mask).sum() == mask.numel() - 27


def test_signed_distance_sign_convention() -> None:
    mask = torch.zeros(9, 9, 9, dtype=torch.bool)
    mask[2:7, 2:7, 2:7] = True
    distance = anatomy.signed_distance(mask)
    assert distance[4, 4, 4] == 2  # centre of the eroded 3^3 cube, two voxels from its outside
    assert distance[0, 4, 4] == -2
    assert (distance[mask & ~anatomy.erode(mask)] == 0).all()


def test_opening_removes_specks_and_closing_fills_holes() -> None:
    mask = torch.zeros(15, 15, 15, dtype=torch.bool)
    mask[3:12, 3:12, 3:12] = True
    speck = mask.clone()
    speck[0, 0, 0] = True
    assert torch.equal(anatomy.open_sphere(speck, (1.0, 1.0, 1.0), 1), anatomy.open_sphere(mask, (1.0, 1.0, 1.0), 1))
    holed = mask.clone()
    holed[7, 7, 7] = False
    assert anatomy.close_sphere(holed, (1.0, 1.0, 1.0), 2)[7, 7, 7]


def test_gradient_of_a_linear_ramp() -> None:
    z, y, x = torch.meshgrid(*(torch.arange(n, dtype=torch.float32) for n in (4, 5, 6)), indexing="ij")
    g = anatomy.gradient(3 * x + 2 * y - z, (1.0, 2.0, 0.5))
    assert torch.allclose(g[1:-1, 1:-1, 1:-1], torch.tensor([3.0, 1.0, -2.0]))


def test_propagate_is_the_box_mean_of_valid_vectors() -> None:
    generator = torch.Generator().manual_seed(1)
    valid = torch.rand(6, 7, 8, generator=generator) > 0.8
    vectors = torch.randn(6, 7, 8, 3, generator=generator) * valid[..., None]
    radius = torch.rand(6, 7, 8, generator=generator) * 3
    result = anatomy.propagate(vectors, valid, radius)
    for index in [(0, 0, 0), (3, 4, 5), (5, 6, 7), (2, 0, 7)]:
        half = int(torch.floor(radius[index] + 1.5))
        box = tuple(slice(max(0, i - half), min(n - 1, i + half) + 1) for i, n in zip(index, valid.shape))
        expected = vectors[box].reshape(-1, 3).sum(0) / (valid[box].sum() + 1e-7)
        assert torch.allclose(result[index], expected, atol=1e-6)


@pytest.mark.parametrize("spacing", [(1.0, 1.0, 1.0), (0.8, 1.0, 2.5)])
def test_bounded_distance_transform_is_exact_up_to_the_bound(spacing: tuple[float, float, float]) -> None:
    mask = _blob((12, 13, 14), seed=2)
    full = anatomy.distance_transform(mask, spacing)
    bounded = anatomy.distance_transform(mask, spacing, max_distance=2.0)
    near = full <= 2.0
    assert torch.equal(bounded[near], full[near]) and (bounded[~near] > 2.0).all()


def test_open_and_close_sphere_handle_empty_masks() -> None:
    empty = torch.zeros((6, 6, 6), dtype=torch.bool)
    assert not anatomy.open_sphere(empty, (1.0, 1.0, 1.0), 2.0).any()
    assert not anatomy.close_sphere(empty, (1.0, 1.0, 1.0), 2.0).any()
    speck = empty.clone()
    speck[3, 3, 3] = True
    assert not anatomy.open_sphere(speck, (1.0, 1.0, 1.0), 2.0).any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_anatomy_primitives_gpu_matches_cpu() -> None:
    mask = _blob((10, 11, 12), seed=3)
    spacing = (0.8, 1.0, 2.5)
    torch.testing.assert_close(
        anatomy.signed_distance(mask.cuda(), spacing).cpu(),
        anatomy.signed_distance(mask, spacing),
        atol=1e-5,
        rtol=1e-5,
    )
    assert torch.equal(
        anatomy.open_sphere(mask.cuda(), spacing, 1.5).cpu(),
        anatomy.open_sphere(mask, spacing, 1.5),
    )
    assert torch.equal(
        anatomy.close_sphere(mask.cuda(), spacing, 1.5).cpu(),
        anatomy.close_sphere(mask, spacing, 1.5),
    )
    surface = mask ^ anatomy.erode(mask)
    normals_cpu, valid_cpu = anatomy.surface_normals(mask.float(), surface, spacing, 0.1)
    normals_gpu, valid_gpu = anatomy.surface_normals(mask.cuda().float(), surface.cuda(), spacing, 0.1)
    assert torch.equal(valid_gpu.cpu(), valid_cpu)
    torch.testing.assert_close(normals_gpu.cpu(), normals_cpu, atol=1e-5, rtol=1e-5)
    radius_cpu = anatomy.signed_distance(valid_cpu).abs()
    torch.testing.assert_close(
        anatomy.propagate(normals_gpu, valid_gpu, radius_cpu.cuda()).cpu(),
        anatomy.propagate(normals_cpu, valid_cpu, radius_cpu),
        atol=1e-5,
        rtol=1e-5,
    )
