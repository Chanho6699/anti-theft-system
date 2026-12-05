"""단계별 비용(시간·호출 수) 측정."""
from __future__ import annotations

import time
from collections import defaultdict
from contextlib import contextmanager
from typing import Dict


class CostMeter:
    def __init__(self):
        self.ms: Dict[str, float] = defaultdict(float)
        self.calls: Dict[str, int] = defaultdict(int)

    @contextmanager
    def time(self, stage: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.ms[stage] += (time.perf_counter() - t0) * 1e3
            self.calls[stage] += 1

    def add(self, stage: str, ms: float, calls: int = 1) -> None:
        self.ms[stage] += ms
        self.calls[stage] += calls

    def as_dict(self) -> Dict[str, Dict[str, float]]:
        return {k: {"ms": round(self.ms[k], 2), "calls": self.calls[k]} for k in sorted(self.ms)}
