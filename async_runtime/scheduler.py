"""由时钟驱动的传感器和动作调度器。"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True, slots=True)
class StreamEvent:
    stream: str
    capture_ts: float


class StreamScheduler:
    """以相互独立的固定频率生成传感器事件。"""

    def __init__(
        self,
        max_events_per_tick: int = 10_000,
        *,
        stamp_sim_ts: bool = False,
        bootstrap_at_reset: bool = False,
    ):
        if isinstance(max_events_per_tick, bool) or max_events_per_tick <= 0:
            raise ValueError("max_events_per_tick must be a positive integer")
        if not isinstance(stamp_sim_ts, bool):
            raise TypeError("stamp_sim_ts must be a boolean")
        if not isinstance(bootstrap_at_reset, bool):
            raise TypeError("bootstrap_at_reset must be a boolean")
        self.max_events_per_tick = max_events_per_tick
        self.stamp_sim_ts = stamp_sim_ts
        self.bootstrap_at_reset = bootstrap_at_reset
        self._intervals: dict[str, float] = {}
        self._phases: dict[str, float] = {}
        self._next_due: dict[str, float] = {}
        self._pending_bootstrap: set[str] = set()

    def register(self, stream_name: str, rate_hz: float, start_ts: float = 0.0) -> None:
        if not isinstance(stream_name, str) or not stream_name.strip():
            raise ValueError("stream_name must be a non-empty string")
        rate_hz = self._positive(rate_hz, "rate_hz")
        start_ts = self._finite(start_ts, "start_ts")
        self._intervals[stream_name] = 1.0 / rate_hz
        self._phases[stream_name] = start_ts
        self._next_due[stream_name] = start_ts
        if self.bootstrap_at_reset and start_ts > 0.0:
            self._pending_bootstrap.add(stream_name)
        else:
            self._pending_bootstrap.discard(stream_name)

    def unregister(self, stream_name: str) -> None:
        self._intervals.pop(stream_name, None)
        self._phases.pop(stream_name, None)
        self._next_due.pop(stream_name, None)
        self._pending_bootstrap.discard(stream_name)

    def tick(self, sim_ts: float) -> list[StreamEvent]:
        sim_ts = self._finite(sim_ts, "sim_ts")
        events: list[StreamEvent] = []
        for stream_name in self._intervals:
            interval = self._intervals[stream_name]
            next_due = self._next_due[stream_name]
            emitted = False
            while next_due <= sim_ts + 1e-12:
                # The roundoff tolerance must never produce a packet from the future.
                capture_ts = sim_ts if self.stamp_sim_ts else min(next_due, sim_ts)
                events.append(StreamEvent(stream=stream_name, capture_ts=capture_ts))
                emitted = True
                next_due += interval
                if len(events) >= self.max_events_per_tick:
                    raise RuntimeError("stream scheduler exceeded max_events_per_tick")
            if stream_name in self._pending_bootstrap:
                self._pending_bootstrap.discard(stream_name)
                if not emitted:
                    events.append(StreamEvent(stream=stream_name, capture_ts=sim_ts))
                    if len(events) >= self.max_events_per_tick:
                        raise RuntimeError("stream scheduler exceeded max_events_per_tick")
            self._next_due[stream_name] = next_due
        events.sort(key=lambda event: (event.capture_ts, event.stream))
        return events

    def reset(self, start_ts: float = 0.0) -> None:
        start_ts = self._finite(start_ts, "start_ts")
        self._pending_bootstrap.clear()
        for stream_name, phase in self._phases.items():
            self._next_due[stream_name] = start_ts + phase
            if self.bootstrap_at_reset and phase > 0.0:
                self._pending_bootstrap.add(stream_name)

    def registrations(self) -> dict[str, float]:
        return {stream: 1.0 / interval for stream, interval in self._intervals.items()}

    def phases(self) -> dict[str, float]:
        return dict(self._phases)

    @staticmethod
    def _finite(value: float, name: str) -> float:
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return value
    @classmethod
    def _positive(cls, value: float, name: str) -> float:
        value = cls._finite(value, name)
        if value <= 0.0:
            raise ValueError(f"{name} must be greater than zero")
        return value
