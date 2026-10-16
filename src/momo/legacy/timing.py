"""Breathing and heartbeat timing consumed by the legacy CuPy motion models."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MotionTiming:
    """Frequencies per minute and phase offsets in radians; duck-compatible with simcbctgenerator's MotionConfig."""

    frequency_breathing: float = 20.0
    frequency_heartbeat: float | None = None
    phase_offset_breathing: float = 0.0
    phase_offset_heart: float = 0.0

    @property
    def time_per_breathing_half_cycle(self) -> float:
        return 30 / self.frequency_breathing

    @property
    def time_per_heartbeat_half_cycle(self) -> float:
        return 30 / self.frequency_heartbeat
