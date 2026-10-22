"""Composable motion models that map time to displacement fields."""

from collections.abc import Iterable

import torch
from torch import Tensor, nn


class MotionModel(nn.Module):
    """Maps time in seconds to forward displacement fields (D,H,W,3) or (T,D,H,W,3)."""

    def forward(self, t: Tensor | float) -> Tensor:
        raise NotImplementedError

    def __add__(self, other: "MotionModel") -> "CompositeMotion":
        return CompositeMotion([self, other])

    def __mul__(self, weight: Tensor) -> "WeightedMotion":
        return WeightedMotion(self, weight)


class DirectionalMotion(MotionModel):
    """Fixed direction field scaled by an amplitude and a signal, zero at reference_time.

    With ``reference_time=None`` the field is zero where the signal is zero.
    """

    def __init__(
        self,
        direction: Tensor,
        amplitude_mm: Tensor | float | tuple[float, float, float],
        signal: nn.Module,
        reference_time: float | None = 0.0,
    ) -> None:
        super().__init__()
        if direction.ndim != 4 or direction.shape[-1] != 3:
            raise ValueError("direction must have shape (D,H,W,3)")
        amplitude = torch.as_tensor(amplitude_mm, dtype=direction.dtype).clone()
        if amplitude.shape not in ((), (3,)):
            raise ValueError("amplitude_mm must be a scalar or one value per axis")
        self.register_buffer("direction", direction.detach().clone())
        self.amplitude_mm = nn.Parameter(amplitude)
        self.signal = signal
        self.reference_time = None if reference_time is None else float(reference_time)
        self.to(device=direction.device, dtype=direction.dtype)

    def forward(self, t: Tensor | float) -> Tensor:
        t = torch.as_tensor(t, dtype=self.direction.dtype, device=self.direction.device)
        state = self.signal(t)
        if self.reference_time is not None:
            state = state - self.signal(t.new_tensor(self.reference_time))
        return state[..., None, None, None, None] * (self.amplitude_mm * self.direction)


class CompositeMotion(MotionModel):
    """Sum of motion models defined on the same grid."""

    def __init__(self, models: Iterable[MotionModel]) -> None:
        super().__init__()
        flat = []
        for model in models:
            flat.extend(model.models if isinstance(model, CompositeMotion) else [model])
        self.models = nn.ModuleList(flat)

    def forward(self, t: Tensor | float) -> Tensor:
        return sum(model(t) for model in self.models)


class WeightedMotion(MotionModel):
    """Motion model scaled voxel-wise by a fixed weight map broadcastable to (D,H,W)."""

    def __init__(self, model: MotionModel, weight: Tensor) -> None:
        super().__init__()
        self.model = model
        self.register_buffer("weight", weight.detach().clone())

    def forward(self, t: Tensor | float) -> Tensor:
        return self.model(t) * self.weight[..., None]
