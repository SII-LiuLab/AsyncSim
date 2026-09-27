"""可确定性复现的时延、抖动和丢包模型。"""

from __future__ import annotations

import math
import random


class LatencyModel:
    """根据固定时延和有界抖动采样数据包可用时间。"""

    def __init__(
        self,
        latency_s: float = 0.0,
        jitter_s: float = 0.0,
        drop_prob: float = 0.0,
        seed: int | None = None,
    ):
        self.latency_s = self._non_negative(latency_s, "latency_s")
        self.jitter_s = self._non_negative(jitter_s, "jitter_s")
        self.drop_prob = self._probability(drop_prob, "drop_prob")
        self._seed = seed
        self._rng = random.Random(seed)

    def should_drop(self) -> bool:
        return self._rng.random() < self.drop_prob

    def sample_delay(self) -> float:
        jitter = self._rng.uniform(-self.jitter_s, self.jitter_s) if self.jitter_s else 0.0
        return max(0.0, self.latency_s + jitter)

    def sample_available_ts(self, capture_ts: float) -> float | None:
        capture_ts = self._finite(capture_ts, "capture_ts")
        if self.should_drop():
            return None
        return capture_ts + self.sample_delay()

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._seed = seed
        self._rng = random.Random(self._seed)

    @staticmethod
    def _finite(value: float, name: str) -> float:
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return value

    @classmethod
    def _non_negative(cls, value: float, name: str) -> float:
        value = cls._finite(value, name)
        if value < 0.0:
            raise ValueError(f"{name} must be non-negative")
        return value

    @classmethod
    def _probability(cls, value: float, name: str) -> float:
        value = cls._finite(value, name)
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be between 0 and 1")
        return value
