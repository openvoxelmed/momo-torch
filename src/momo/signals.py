"""Time signals that drive motion models."""

import torch
from torch import Tensor, nn


class Periodic(nn.Module):
    """sin(2π (t / period_s + phase)) with period in seconds and phase in cycles."""

    def __init__(self, period_s: float, phase: float = 0.0) -> None:
        super().__init__()
        if period_s <= 0:
            raise ValueError("period_s must be positive")
        self.period_s = nn.Parameter(torch.tensor(float(period_s)))
        self.phase = nn.Parameter(torch.tensor(float(phase)))

    def forward(self, t: Tensor) -> Tensor:
        return torch.sin(2 * torch.pi * (t / self.period_s + self.phase))
