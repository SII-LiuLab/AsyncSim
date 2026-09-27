"""异步数据流与动作行为的指标采集。"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

from async_runtime.packet import ActionPacket, StreamPacket


@dataclass(slots=True)
class _StreamMetrics:
    produced: int = 0
    dropped: int = 0
    injected_dropped: int = 0
    overflow_dropped: int = 0
    reads: int = 0
    misses: int = 0
    fallbacks: int = 0
    ages: list[float] = field(default_factory=list)


class MetricsRecorder:
    """在无外部依赖的情况下采集原始计数器和时延样本。"""

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self._streams: dict[str, _StreamMetrics] = {}
        self._actions_submitted = 0
        self._actions_applied = 0
        self._actions_expired = 0
        self._action_latencies: list[float] = []
        self._ticks = 0

    def tick(self) -> None:
        self._ticks += 1

    def record_stream_produced(self, stream: str, packet: StreamPacket | None = None) -> None:
        stats = self._stream(stream)
        stats.produced += 1
        if packet is not None and packet.stream != stream:
            raise ValueError(f"packet stream {packet.stream!r} does not match {stream!r}")

    def record_stream_dropped(self, stream: str, count: int = 1, *, reason: str = "injected") -> None:
        stats = self._stream(stream)
        count = self._positive_int(count, "count")
        if reason == "injected":
            stats.injected_dropped += count
        elif reason == "overflow":
            stats.overflow_dropped += count
        else:
            raise ValueError("drop reason must be injected or overflow")
        stats.dropped += count

    def record_stream_read(
        self,
        stream: str,
        packet: StreamPacket | None,
        now: float,
        fallback: bool = False,
    ) -> None:
        stats = self._stream(stream)
        now = self._finite(now, "now")
        stats.reads += 1
        if packet is None:
            stats.misses += 1
        else:
            if packet.stream != stream:
                raise ValueError(f"packet stream {packet.stream!r} does not match {stream!r}")
            stats.ages.append(max(0.0, now - packet.capture_ts))
        if fallback:
            stats.fallbacks += 1

    def record_action_submitted(self) -> None:
        self._actions_submitted += 1

    def record_action_applied(self, packet: ActionPacket, sim_ts: float) -> None:
        sim_ts = self._finite(sim_ts, "sim_ts")
        self._actions_applied += 1
        self._action_latencies.append(max(0.0, sim_ts - packet.issued_ts))

    def record_action_expired(self, count: int = 1) -> None:
        self._actions_expired += self._positive_int(count, "count")

    def snapshot(self) -> dict[str, object]:
        return {
            "ticks": self._ticks,
            "actions": {
                "submitted": self._actions_submitted,
                "applied": self._actions_applied,
                "expired": self._actions_expired,
                "latency_s": self._distribution(self._action_latencies),
            },
            "streams": {
                name: {
                    "produced": stats.produced,
                    "dropped": stats.dropped,
                    "injected_dropped": stats.injected_dropped,
                    "overflow_dropped": stats.overflow_dropped,
                    "reads": stats.reads,
                    "misses": stats.misses,
                    "fallbacks": stats.fallbacks,
                    "age_s": self._distribution(stats.ages),
                }
                for name, stats in sorted(self._streams.items())
            },
        }

    def _stream(self, stream: str) -> _StreamMetrics:
        if not isinstance(stream, str) or not stream.strip():
            raise ValueError("stream must be a non-empty string")
        return self._streams.setdefault(stream, _StreamMetrics())

    @staticmethod
    def _distribution(values: list[float]) -> dict[str, float | int | None]:
        if not values:
            return {"count": 0, "mean": None, "p50": None, "p95": None, "max": None}
        values = sorted(values)
        return {
            "count": len(values),
            "mean": sum(values) / len(values),
            "p50": MetricsRecorder._percentile(values, 0.50),
            "p95": MetricsRecorder._percentile(values, 0.95),
            "max": values[-1],
        }

    @staticmethod
    def _percentile(values: list[float], quantile: float) -> float:
        index = min(len(values) - 1, max(0, math.ceil(quantile * len(values)) - 1))
        return values[index]

    @staticmethod
    def _finite(value: float, name: str) -> float:
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return value

    @staticmethod
    def _positive_int(value: int, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
        return value
