"""PyTorch morphology and direction propagation for the heuristic motion models.

Masks and volumes are ``(D,H,W)`` tensors in array order. ``spacing`` is
``(x, y, z)`` in mm, as returned by SimpleITK's ``GetSpacing()``.
"""

from collections.abc import Sequence
from math import ceil

import torch
import torch.nn.functional as F
from torch import Tensor

Spacing = Sequence[float]


def divide(values: Tensor, divisor: float) -> Tensor:
    """IEEE division; CUDA turns ``tensor / python_float`` into a reciprocal multiply."""
    return values / values.new_tensor(divisor)


def _squared_distance_along(values: Tensor, axis: int, step: float, window: int) -> Tensor:
    """min over |i - j| <= window of values[j] + ((i - j) * step)^2 along one axis.

    Rounds to float32 like cuCIM's fused multiply-add. The sum is taken in
    float32 when the squared offsets are exact in float32, else in float64.
    """
    lines = values.movedim(axis, -1)
    n = lines.shape[-1]
    index = torch.arange(n, device=values.device)
    if window >= n - 1:  # every position on the line is a candidate
        shifts = index[:, None] - index[None, :]
    else:  # candidates i - window .. i + window
        shifts = torch.arange(-window, window + 1, device=values.device)
    offset = (shifts.float() * step).double().square()
    if torch.equal(offset, offset.float().double()):
        offset = offset.float()
    flat = lines.reshape(-1, n).to(offset.dtype)
    if window >= n - 1:
        candidates = flat[:, None, :]
    else:
        candidates = F.pad(flat, (window, window), value=torch.inf).unfold(-1, 2 * window + 1, 1)
    out = torch.empty_like(flat)
    chunk = max(1, 2**22 // (n * shifts.shape[-1]))
    for start in range(0, out.shape[0], chunk):
        out[start : start + chunk] = (candidates[start : start + chunk] + offset).amin(-1)
    return out.float().reshape(lines.shape).movedim(-1, axis)


def distance_transform(
    mask: Tensor, spacing: Spacing = (1.0, 1.0, 1.0), max_distance: float = torch.inf
) -> Tensor:
    """Euclidean distance in mm from each True voxel to the nearest False voxel.

    Exact up to ``max_distance``; larger distances are only guaranteed to exceed
    it, which lets every pass search a narrow band. Separable over z, y, x like
    the cuCIM kernel; isotropic spacing uses integer voxel distances scaled at the end.
    """
    if mask.all():
        raise ValueError("mask needs at least one False voxel")
    zyx = [float(s) for s in reversed(spacing)]
    isotropic = len(set(zyx)) == 1
    squared = torch.where(mask, torch.inf, 0.0)
    for axis, s in enumerate(zyx):
        window = mask.shape[axis] if max_distance == torch.inf else ceil(max_distance / s)
        squared = _squared_distance_along(squared, axis, 1.0 if isotropic else s, window)
    distance = squared.sqrt()
    return distance * zyx[0] if isotropic else distance


def erode(mask: Tensor) -> Tensor:
    """3x3x3 binary erosion; voxels beyond the border repeat the edge."""
    outside = F.pad((~mask).float()[None, None], (1,) * 6, mode="replicate")
    return F.max_pool3d(outside, 3, stride=1)[0, 0] == 0


def signed_distance(
    mask: Tensor, spacing: Spacing = (1.0, 1.0, 1.0), max_distance: float = torch.inf
) -> Tensor:
    """Distance in mm, positive inside (to the eroded mask's border), negative outside."""
    return distance_transform(erode(mask), spacing, max_distance) - distance_transform(
        ~mask, spacing, max_distance
    )


def border_distance(
    mask: Tensor, spacing: Spacing = (1.0, 1.0, 1.0), max_distance: float = torch.inf
) -> Tensor:
    """Signed distance to the mask border: positive inside, negative outside."""
    return distance_transform(mask, spacing, max_distance) - distance_transform(
        ~mask, spacing, max_distance
    )


def open_sphere(mask: Tensor, spacing: Spacing, radius: float) -> Tensor:
    """Erode then dilate by a ball of ``radius`` mm."""
    if not mask.any() or mask.all():
        return mask.clone()
    mask = border_distance(mask, spacing, radius + 1) - 0.5 >= radius
    if not mask.any():
        return mask
    return border_distance(mask, spacing, radius + 1) + 0.5 >= -radius


def close_sphere(mask: Tensor, spacing: Spacing, radius: float) -> Tensor:
    """Dilate then erode by a ball of ``radius`` mm, zero-padding the border first."""
    if not mask.any():
        return mask.clone()
    pad = [ceil(radius / s) for s in spacing]  # (x, y, z)
    padded = F.pad(mask, (pad[0], pad[0], pad[1], pad[1], pad[2], pad[2]))
    padded = border_distance(padded, spacing, radius + 1) + 0.5 >= -radius
    padded = border_distance(padded, spacing, radius + 1) - 0.5 >= radius
    z, y, x = (slice(p, p + n) for p, n in zip(reversed(pad), mask.shape))
    return padded[z, y, x]


def gradient(volume: Tensor, spacing: Spacing) -> Tensor:
    """Central differences per mm with edge-replicated borders, components (x, y, z)."""
    p = F.pad(volume[None, None], (1,) * 6, mode="replicate")[0, 0]
    sx, sy, sz = (p.new_tensor(s) for s in spacing)  # see divide()
    gz = (p[2:, 1:-1, 1:-1] - p[:-2, 1:-1, 1:-1]) / 2.0 / sz
    gy = (p[1:-1, 2:, 1:-1] - p[1:-1, :-2, 1:-1]) / 2.0 / sy
    gx = (p[1:-1, 1:-1, 2:] - p[1:-1, 1:-1, :-2]) / 2.0 / sx
    return torch.stack((gx, gy, gz), dim=-1)


def surface_normals(volume: Tensor, surface: Tensor, spacing: Spacing, min_gradient: float):
    """Unit gradient vectors on surface voxels whose gradient exceeds ``min_gradient``.

    Returns the normals (zero elsewhere) and the mask of voxels that carry one.
    """
    g = gradient(volume, spacing)
    gx, gy, gz = g.unbind(-1)
    valid = ((gx**2 + gy**2 + gz**2).sqrt() > min_gradient) & surface
    g = torch.where(valid[..., None], g, 0.0)
    gx, gy, gz = g.unbind(-1)
    return g / ((gx**2 + gy**2 + gz**2).sqrt() + 0.00001)[..., None], valid


def _box_sum(values: Tensor, low: list[Tensor], high: list[Tensor]) -> Tensor:
    """Sum of ``values`` over [low, high) per voxel, from a float64 summed-area table."""
    table = F.pad(values.double(), (1, 0, 1, 0, 1, 0))
    for axis in range(3):
        table = table.cumsum(axis)
    (z1, y1, x1), (z2, y2, x2) = low, high
    return (
        table[z2, y2, x2] - table[z1, y2, x2] - table[z2, y1, x2] - table[z2, y2, x1]
        + table[z1, y1, x2] + table[z1, y2, x1] + table[z2, y1, x1] - table[z1, y1, x1]
    )


def propagate(vectors: Tensor, valid: Tensor, radius: Tensor) -> Tensor:
    """Spread sparse vectors: mean of the valid vectors in a box around each voxel.

    The box half-size is ``round(radius + 1)`` voxels and is clipped at the
    volume border. With ``radius`` the distance to the nearest valid voxel,
    every box reaches at least one valid vector.
    """
    shifted = radius + 1
    half = (shifted.floor() + (shifted - shifted.floor() >= 0.5)).long()  # CUDA round()
    low, high = [], []
    for axis, n in enumerate(valid.shape):
        index = torch.arange(n, device=valid.device).reshape([-1 if a == axis else 1 for a in range(3)])
        low.append((index - half).clamp_min(0))
        high.append((index + half).clamp_max(n - 1) + 1)
    count = (_box_sum(valid, low, high) + 1e-7).float()
    sums = [_box_sum(vectors[..., c], low, high).float() for c in range(3)]
    return torch.stack([s / count for s in sums], dim=-1)
