"""Episode-scoped sample relating simulator and monotonic controller time."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class TimeBridge:
    episode_id: str
    sim_ts: float
    monotonic_ns: int

    def sim_to_monotonic_ns(self, episode_id: str, sim_ts: float) -> int:
        if episode_id != self.episode_id:
            raise ValueError("time bridge episode mismatch")
        if not math.isfinite(sim_ts):
            raise ValueError("sim_ts must be finite")
        return self.monotonic_ns + round((sim_ts - self.sim_ts) * 1_000_000_000)
