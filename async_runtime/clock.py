"""异步运行时使用的仿真时钟抽象。"""

from __future__ import annotations

from abc import ABC, abstractmethod
import time


class SimClock(ABC):
    """分离仿真时间与机器时间的时钟接口。"""

    @abstractmethod
    def now(self) -> float:
        """返回当前仿真时间，单位为秒。"""

    @abstractmethod
    def wall_now_ns(self) -> int:
        """返回单调递增的机器时间戳，单位为纳秒。"""

    @abstractmethod
    def advance(self, dt: float) -> None:
        """将时钟向前推进 ``dt`` 秒。"""

    @abstractmethod
    def sleep_until(self, sim_ts: float) -> None:
        """按照当前时钟语义等待至 ``sim_ts``。"""

    @abstractmethod
    def reset(self, start_ts: float = 0.0) -> None:
        """将仿真时间重置为 ``start_ts``。"""


def _validate_timestamp(value: float, name: str) -> float:
    value = float(value)
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{name} must be finite")
    return value


def _validate_duration(value: float, name: str = "dt") -> float:
    value = _validate_timestamp(value, name)
    if value < 0.0:
        raise ValueError(f"{name} must be non-negative")
    return value


class DeterministicClock(SimClock):
    """适用于确定性回放和测试的手动推进时钟。"""

    def __init__(self, start_ts: float = 0.0):
        self._sim_ts = _validate_timestamp(start_ts, "start_ts")

    def now(self) -> float:
        return self._sim_ts

    def wall_now_ns(self) -> int:
        return time.monotonic_ns()

    def advance(self, dt: float) -> None:
        self._sim_ts += _validate_duration(dt)

    def sleep_until(self, sim_ts: float) -> None:
        target = _validate_timestamp(sim_ts, "sim_ts")
        if target < self._sim_ts:
            raise ValueError("sim_ts must not move backwards")
        self._sim_ts = target

    def reset(self, start_ts: float = 0.0) -> None:
        self._sim_ts = _validate_timestamp(start_ts, "start_ts")


class RealtimeClock(SimClock):
    """由机器时钟驱动且速度可配置的仿真时钟。"""

    def __init__(self, start_ts: float = 0.0, speed_factor: float = 1.0):
        self._start_sim_ts = _validate_timestamp(start_ts, "start_ts")
        self._speed_factor = self._validate_speed(speed_factor)
        self._start_wall_ns = time.monotonic_ns()

    @staticmethod
    def _validate_speed(speed_factor: float) -> float:
        speed_factor = _validate_timestamp(speed_factor, "speed_factor")
        if speed_factor <= 0.0:
            raise ValueError("speed_factor must be greater than zero")
        return speed_factor

    @property
    def speed_factor(self) -> float:
        return self._speed_factor

    def now(self) -> float:
        elapsed_s = (time.monotonic_ns() - self._start_wall_ns) / 1_000_000_000.0
        return self._start_sim_ts + elapsed_s * self._speed_factor

    def wall_now_ns(self) -> int:
        return time.monotonic_ns()

    def advance(self, dt: float) -> None:
        self.sleep_until(self.now() + _validate_duration(dt))

    def sleep_until(self, sim_ts: float) -> None:
        target = _validate_timestamp(sim_ts, "sim_ts")
        remaining_sim_s = target - self.now()
        if remaining_sim_s > 0.0:
            time.sleep(remaining_sim_s / self._speed_factor)

    def reset(self, start_ts: float = 0.0) -> None:
        self._start_sim_ts = _validate_timestamp(start_ts, "start_ts")
        self._start_wall_ns = time.monotonic_ns()
