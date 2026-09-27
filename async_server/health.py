"""AsyncSim 服务健康状态。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class HealthStatus:
    """描述 simulator loop 和当前 episode 的可用状态。"""

    ready: bool
    loop_running: bool
    registered_streams: tuple[str, ...]
    episode: dict[str, Any] | None = None
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
