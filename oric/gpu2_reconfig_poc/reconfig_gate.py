"""Per-step counters filled from patched-NCCL JSONL events."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


STATE_NAME = {0: "UNSET", 1: "DP", 2: "PP", 3: "TP"}


@dataclass
class StepStats:
    validations: int = 0
    transitions: int = 0
    delay_requested_ns: int = 0
    delay_achieved_ns: List[int] = field(default_factory=list)
    bucket_nbytes: List[int] = field(default_factory=list)
    current_state: Optional[str] = None
    events: List[dict] = field(default_factory=list)


class EventTail:
    """Read newly appended JSONL records from the NCCL gate."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.pos = 0

    def poll(self) -> List[dict]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as fh:
            fh.seek(self.pos)
            chunk = fh.read()
            self.pos = fh.tell()
        events = []
        for line in chunk.splitlines():
            line = line.strip()
            if line:
                events.append(json.loads(line))
        return events


class ReconfigGate:
    """Holds per-step counters for JSON logs. NCCL env vars do the real gating."""

    def __init__(self, rank: int) -> None:
        self.rank = int(rank)
        self.stats = StepStats()

    def reset_step(self, step: int) -> None:
        del step
        requested = int(os.environ.get("RECONFIG_DELAY_NS") or 0)
        self.stats = StepStats(delay_requested_ns=requested)

    def ingest_kernel_events(self, events: List[dict]) -> None:
        self.stats.events = list(events)
        self.stats.validations = sum(1 for e in events if int(e.get("err", 1)) == 0)
        self.stats.transitions = sum(int(e.get("transitioned") or 0) for e in events)
        achieved = []
        for e in events:
            if int(e.get("delayed") or 0):
                achieved.append(int(float(e.get("delay_ns") or 0)))
        self.stats.delay_achieved_ns = achieved
        if events:
            req = int(events[-1].get("required") or 0)
            self.stats.current_state = events[-1].get("required_name") or STATE_NAME.get(req)
