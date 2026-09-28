"""异步运行时交换的类型化数据包。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import math
from typing import Any


class PacketValidationError(ValueError):
    """数据包不满足传输协议约束时抛出。"""


class DuplicateSequenceError(ValueError):
    """同一序列号被用于不同内容时抛出。"""


def _finite(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise PacketValidationError(f"{name} must be finite")
    return value


def _non_empty(value: str, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PacketValidationError(f"{name} must be a non-empty string")
    return value


def _non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise PacketValidationError(f"{name} must be a non-negative integer")
    return value


def _mapping(value: Mapping[str, Any], name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise PacketValidationError(f"{name} must be a mapping")
    return dict(value)


@dataclass(frozen=True, slots=True)
class StreamPacket:
    episode_id: str
    stream: str
    seq: int
    capture_ts: float
    available_ts: float
    payload: Any
    wall_ts_ns: int = 0
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "episode_id", _non_empty(self.episode_id, "episode_id"))
        object.__setattr__(self, "stream", _non_empty(self.stream, "stream"))
        object.__setattr__(self, "seq", _non_negative_int(self.seq, "seq"))
        capture_ts = _finite(self.capture_ts, "capture_ts")
        available_ts = _finite(self.available_ts, "available_ts")
        if available_ts < capture_ts:
            raise PacketValidationError("available_ts must be greater than or equal to capture_ts")
        object.__setattr__(self, "capture_ts", capture_ts)
        object.__setattr__(self, "available_ts", available_ts)
        object.__setattr__(self, "wall_ts_ns", _non_negative_int(self.wall_ts_ns, "wall_ts_ns"))
        object.__setattr__(self, "metadata", _mapping(self.metadata, "metadata"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StreamPacket:
        values = _mapping(data, "packet")
        required = {"episode_id", "stream", "seq", "capture_ts", "available_ts", "payload"}
        missing = required.difference(values)
        if missing:
            raise PacketValidationError(f"stream packet missing fields: {sorted(missing)}")
        return cls(**values)


@dataclass(frozen=True, slots=True)
class EpisodeInfo:
    episode_id: str
    seed: int | None
    state: str
    sim_ts: float

    def __post_init__(self) -> None:
        object.__setattr__(self, "episode_id", _non_empty(self.episode_id, "episode_id"))
        if self.seed is not None:
            object.__setattr__(self, "seed", _non_negative_int(self.seed, "seed"))
        object.__setattr__(self, "state", _non_empty(self.state, "state"))
        object.__setattr__(self, "sim_ts", _finite(self.sim_ts, "sim_ts"))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
