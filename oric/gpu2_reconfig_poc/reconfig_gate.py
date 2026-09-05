"""Stats stub. The neighbor gate lives in patched NCCL, not in Python."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


@dataclass
class StepStats:
    validations: int = 0
    transitions: int = 0
    delay_requested_ns: int = 0
    delay_achieved_ns: List[int] = field(default_factory=list)
    bucket_nbytes: List[int] = field(default_factory=list)


class ReconfigGate:
    """Holds per-step counters for JSON logs. NCCL env vars do the real gating."""

    def __init__(self, rank: int) -> None:
        self.rank = int(rank)
        self.stats = StepStats()

    def reset_step(self, step: int) -> None:
        del step
        self.stats = StepStats()
