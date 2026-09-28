"""加载、合并并严格校验异步评测 profile。"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any

import yaml

from async_runtime.clock import DeterministicClock, RealtimeClock, SimClock
from async_runtime.episode import AsyncEpisodeRuntime
from async_runtime.latency import LatencyModel


class ProfileValidationError(ValueError):
    """Profile 缺少字段、包含未知字段或字段值非法。"""


@dataclass(frozen=True, slots=True)
class ClockProfile:
    mode: str
    speed_factor: float
    physics_dt_s: float

    def create(self) -> SimClock:
        if self.mode == "deterministic":
            return DeterministicClock()
        return RealtimeClock(speed_factor=self.speed_factor)


@dataclass(frozen=True, slots=True)
class ActionProfile:
    policy: str
    hold: bool
    apply_delay_ms: float
    expires_after_ms: float | None

    def timestamps(self, issued_ts: float) -> tuple[float, float | None]:
        issued_ts = _non_negative_float(issued_ts, "issued_ts")
        apply_after = issued_ts + self.apply_delay_ms / 1000.0
        expires_at = None if self.expires_after_ms is None else apply_after + self.expires_after_ms / 1000.0
        return apply_after, expires_at


@dataclass(frozen=True, slots=True)
class StreamProfile:
    rate_hz: float
    latency_ms: float
    jitter_ms: float
    drop_prob: float
    buffer_size: int
    overflow: str

    def latency_model(self) -> LatencyModel:
        return LatencyModel(
            latency_s=self.latency_ms / 1000.0,
            jitter_s=self.jitter_ms / 1000.0,
            drop_prob=self.drop_prob,
        )


@dataclass(frozen=True, slots=True)
class AsyncProfile:
    schema_version: int
    name: str
    condition: str
    clock: ClockProfile
    actions: ActionProfile
    streams: Mapping[str, StreamProfile]
    source: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "name": self.name,
            "condition": self.condition,
            "clock": asdict(self.clock),
            "actions": asdict(self.actions),
            "streams": {name: asdict(profile) for name, profile in sorted(self.streams.items())},
        }

    def create_runtime(self, producers: Mapping[str, Callable[[str, float], Any]]) -> AsyncEpisodeRuntime:
        """按 profile 构造纯 CPU runtime；调用方继续绑定 physics/action/task adapter。"""
        if not isinstance(producers, Mapping):
            raise TypeError("producers must be a mapping")
        missing = set(self.streams) - set(producers)
        extra = set(producers) - set(self.streams)
        if missing or extra:
            raise ValueError(f"producer streams do not match profile; missing={sorted(missing)}, extra={sorted(extra)}")
        runtime = AsyncEpisodeRuntime(
            clock=self.clock.create(),
            physics_dt=self.clock.physics_dt_s,
            action_policy=self.actions.policy,
            command_delay_s=self.actions.apply_delay_ms / 1000.0,
        )
        for stream, stream_profile in self.streams.items():
            runtime.register_stream(
                stream,
                stream_profile.rate_hz,
                producers[stream],
                capacity=stream_profile.buffer_size,
                overflow=stream_profile.overflow,
                latency=stream_profile.latency_model(),
            )
        return runtime


_ROOT_KEYS = {"schema_version", "name", "condition", "clock", "actions", "streams", "extends"}
_CLOCK_KEYS = {"mode", "speed_factor", "physics_dt_s"}
_ACTION_KEYS = {"policy", "hold", "apply_delay_ms", "expires_after_ms"}
_STREAM_KEYS = {"rate_hz", "latency_ms", "jitter_ms", "drop_prob", "buffer_size", "overflow"}


def load_profile(path: str | Path) -> AsyncProfile:
    """加载 profile；``extends`` 路径相对于当前文件解析。"""
    source = Path(path).expanduser().resolve()
    data = _load_with_parents(source, ())
    return _parse_profile(data, source)


def dump_profile(profile: AsyncProfile, path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(profile.to_dict(), sort_keys=False, allow_unicode=True), encoding="utf-8")
    return target


def _load_with_parents(path: Path, stack: tuple[Path, ...]) -> dict[str, Any]:
    if path in stack:
        chain = " -> ".join(str(item) for item in (*stack, path))
        raise ProfileValidationError(f"profile extends cycle: {chain}")
    if not path.is_file():
        raise FileNotFoundError(path)
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, Mapping):
        raise ProfileValidationError(f"profile {path} must contain a mapping")
    data = dict(loaded)
    _reject_unknown(data, _ROOT_KEYS, f"profile {path}")
    parent = data.pop("extends", None)
    if parent is None:
        return data
    if not isinstance(parent, str) or not parent.strip():
        raise ProfileValidationError("extends must be a non-empty relative or absolute path")
    parent_path = Path(parent).expanduser()
    if not parent_path.is_absolute():
        parent_path = path.parent / parent_path
    base = _load_with_parents(parent_path.resolve(), (*stack, path))
    return _deep_merge(base, data)


def _parse_profile(data: Mapping[str, Any], source: Path) -> AsyncProfile:
    _require_keys(data, _ROOT_KEYS - {"extends"}, "profile")
    version = _positive_int(data["schema_version"], "schema_version")
    if version != 1:
        raise ProfileValidationError(f"unsupported profile schema_version {version}")
    name = _non_empty(data["name"], "name")
    condition = _non_empty(data["condition"], "condition")

    clock_data = _mapping(data["clock"], "clock")
    _exact_keys(clock_data, _CLOCK_KEYS, "clock")
    mode = _non_empty(clock_data["mode"], "clock.mode")
    if mode not in {"deterministic", "realtime"}:
        raise ProfileValidationError("clock.mode must be deterministic or realtime")
    clock = ClockProfile(
        mode=mode,
        speed_factor=_positive_float(clock_data["speed_factor"], "clock.speed_factor"),
        physics_dt_s=_positive_float(clock_data["physics_dt_s"], "clock.physics_dt_s"),
    )

    action_data = _mapping(data["actions"], "actions")
    _exact_keys(action_data, _ACTION_KEYS, "actions")
    policy = _non_empty(action_data["policy"], "actions.policy")
    if policy not in {"fifo", "latest_wins"}:
        raise ProfileValidationError("actions.policy must be fifo or latest_wins")
    hold = action_data["hold"]
    if not isinstance(hold, bool):
        raise ProfileValidationError("actions.hold must be a boolean")
    expires = action_data["expires_after_ms"]
    actions = ActionProfile(
        policy=policy,
        hold=hold,
        apply_delay_ms=_non_negative_float(action_data["apply_delay_ms"], "actions.apply_delay_ms"),
        expires_after_ms=(None if expires is None else _positive_float(expires, "actions.expires_after_ms")),
    )

    stream_data = _mapping(data["streams"], "streams")
    if not stream_data:
        raise ProfileValidationError("streams must contain at least one stream")
    streams = {}
    for raw_name, raw_profile in stream_data.items():
        name_value = _non_empty(raw_name, "stream name")
        values = _mapping(raw_profile, f"streams.{name_value}")
        _exact_keys(values, _STREAM_KEYS, f"streams.{name_value}")
        overflow = _non_empty(values["overflow"], f"streams.{name_value}.overflow")
        if overflow not in {"drop_old", "drop_new", "error"}:
            raise ProfileValidationError(f"streams.{name_value}.overflow must be drop_old, drop_new or error")
        drop_prob = _finite_float(values["drop_prob"], f"streams.{name_value}.drop_prob")
        if not 0.0 <= drop_prob <= 1.0:
            raise ProfileValidationError(f"streams.{name_value}.drop_prob must be between 0 and 1")
        streams[name_value] = StreamProfile(
            rate_hz=_positive_float(values["rate_hz"], f"streams.{name_value}.rate_hz"),
            latency_ms=_non_negative_float(values["latency_ms"], f"streams.{name_value}.latency_ms"),
            jitter_ms=_non_negative_float(values["jitter_ms"], f"streams.{name_value}.jitter_ms"),
            drop_prob=drop_prob,
            buffer_size=_positive_int(values["buffer_size"], f"streams.{name_value}.buffer_size"),
            overflow=overflow,
        )
    return AsyncProfile(version, name, condition, clock, actions, streams, source)


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = deepcopy(dict(base))
    for key, value in override.items():
        current = merged.get(key)
        if isinstance(current, Mapping) and isinstance(value, Mapping):
            merged[key] = _deep_merge(current, value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ProfileValidationError(f"{name} must be a mapping")
    return dict(value)


def _exact_keys(data: Mapping[str, Any], expected: set[str], name: str) -> None:
    _reject_unknown(data, expected, name)
    _require_keys(data, expected, name)


def _reject_unknown(data: Mapping[str, Any], expected: set[str], name: str) -> None:
    unknown = set(data) - expected
    if unknown:
        raise ProfileValidationError(f"{name} contains unknown fields: {sorted(unknown)}")


def _require_keys(data: Mapping[str, Any], expected: set[str], name: str) -> None:
    missing = expected - set(data)
    if missing:
        raise ProfileValidationError(f"{name} is missing fields: {sorted(missing)}")


def _non_empty(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProfileValidationError(f"{name} must be a non-empty string")
    return value


def _finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool):
        raise ProfileValidationError(f"{name} must be a finite number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ProfileValidationError(f"{name} must be a finite number") from exc
    if not math.isfinite(number):
        raise ProfileValidationError(f"{name} must be a finite number")
    return number


def _positive_float(value: Any, name: str) -> float:
    number = _finite_float(value, name)
    if number <= 0.0:
        raise ProfileValidationError(f"{name} must be greater than zero")
    return number


def _non_negative_float(value: Any, name: str) -> float:
    number = _finite_float(value, name)
    if number < 0.0:
        raise ProfileValidationError(f"{name} must be non-negative")
    return number


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ProfileValidationError(f"{name} must be a positive integer")
    return value
