"""AsyncSim 带版本且与传输方式无关的请求和响应结构。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any

PROTOCOL_VERSION = "v1"
OPERATIONS = frozenset(
    {
        "health",
        "reset",
        "subscribe",
        "poll",
        "get_latest",
        "read_snapshot",
        "submit_command",
        "submit_action_chunk",
        "get_metrics",
        "get_result",
        "close",
        "group_prepare",
        "group_start",
        "group_handoff_dispatch",
        "group_handoff_forwarded",
        "env_bind",
        "handoff_begin",
        "handoff_forwarded",
        "handoff_fail",
    }
)


class ProtocolError(ValueError):
    """传输请求或响应违反协议结构时抛出。"""


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ProtocolError(f"{name} must be a mapping")
    return dict(value)


def _string(value: Any, name: str, *, allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty and not value.strip()):
        qualifier = "a string" if allow_empty else "a non-empty string"
        raise ProtocolError(f"{name} must be {qualifier}")
    return value


@dataclass(frozen=True, slots=True)
class Request:
    request_id: str
    op: str
    payload: Mapping[str, Any] = field(default_factory=dict)
    version: str = PROTOCOL_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_id", _string(self.request_id, "request_id"))
        object.__setattr__(self, "op", _string(self.op, "op"))
        if self.op not in OPERATIONS:
            raise ProtocolError(f"unsupported op {self.op!r}; expected one of {sorted(OPERATIONS)}")
        object.__setattr__(self, "payload", _mapping(self.payload, "payload"))
        object.__setattr__(self, "version", _string(self.version, "version"))
        if self.version != PROTOCOL_VERSION:
            raise ProtocolError(f"unsupported protocol version {self.version!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Request:
        values = _mapping(data, "request")
        for field_name in ("request_id", "op"):
            if field_name not in values:
                raise ProtocolError(f"request missing field {field_name!r}")
        return cls(**values)


@dataclass(frozen=True, slots=True)
class Response:
    request_id: str
    ok: bool
    payload: Mapping[str, Any] = field(default_factory=dict)
    error: Mapping[str, Any] | None = None
    version: str = PROTOCOL_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_id", _string(self.request_id, "request_id"))
        if not isinstance(self.ok, bool):
            raise ProtocolError("ok must be a boolean")
        object.__setattr__(self, "payload", _mapping(self.payload, "payload"))
        if self.error is not None:
            object.__setattr__(self, "error", _mapping(self.error, "error"))
            if self.ok:
                raise ProtocolError("successful response cannot contain error")
        elif not self.ok:
            raise ProtocolError("failed response must contain error")
        object.__setattr__(self, "version", _string(self.version, "version"))
        if self.version != PROTOCOL_VERSION:
            raise ProtocolError(f"unsupported protocol version {self.version!r}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Response:
        values = _mapping(data, "response")
        for field_name in ("request_id", "ok"):
            if field_name not in values:
                raise ProtocolError(f"response missing field {field_name!r}")
        return cls(**values)


def validate_request(data: Mapping[str, Any]) -> Request:
    """在不指定传输方式的情况下解析并校验请求。"""
    return Request.from_dict(data)


def validate_response(data: Mapping[str, Any]) -> Response:
    """在不指定传输方式的情况下解析并校验响应。"""
    return Response.from_dict(data)
