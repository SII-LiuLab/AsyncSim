"""ManiMux 所需的最小 AsyncSim 客户端协议。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from async_runtime.packet import ActionPacket


class AsyncSimBackend(Protocol):
    """允许 ManiMux 在真实网络客户端和测试替身之间切换。"""

    episode_id: str | None

    async def connect(self) -> Any: ...

    async def health(self) -> dict[str, Any]: ...

    async def reset(self, *, seed: int | None = None, episode_id: str | None = None) -> dict[str, Any]: ...

    async def subscribe(self, streams: Sequence[str]) -> dict[str, Any]: ...

    async def poll(
        self,
        stream: str,
        *,
        after_seq: int | None = None,
        sim_ts: float | None = None,
    ) -> list[dict[str, Any]]: ...

    async def get_latest(self, stream: str, *, sim_ts: float | None = None) -> dict[str, Any] | None: ...

    async def submit_action(
        self,
        packet: ActionPacket | Mapping[str, Any],
        *,
        request_id: str | None = None,
    ) -> dict[str, Any]: ...

    async def get_metrics(self) -> dict[str, Any]: ...

    async def get_result(self) -> dict[str, Any]: ...

    async def close(self) -> None: ...
