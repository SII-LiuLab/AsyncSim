"""策略访问 AsyncSim 的唯一 ManiMux-facing 接口。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from async_mux.action_mux import ActionMux
from async_mux.audit import AuditRecorder
from async_mux.backend import AsyncSimBackend
from async_mux.observation_mux import ObservationMux, ObservationSnapshot, StreamRequirement


class AsyncMuxInterface:
    """统一 reset、异步 stream 读取、snapshot 组装和动作提交。"""

    def __init__(self, backend: AsyncSimBackend, *, audit: AuditRecorder | None = None):
        self.backend = backend
        self.audit = audit or AuditRecorder()
        self.observations = ObservationMux(backend, self.audit)
        self.actions = ActionMux(backend, self.audit)
        self.episode_id: str | None = None

    async def connect(self) -> AsyncMuxInterface:
        await self.backend.connect()
        return self

    async def reset(self, *, seed: int | None = None, episode_id: str | None = None) -> dict[str, Any]:
        requirements = self.observations.requirements
        info = await self.backend.reset(seed=seed, episode_id=episode_id)
        current_episode = str(info["episode_id"])
        self.episode_id = current_episode
        self.audit.reset(current_episode)
        self.observations.reset(current_episode)
        self.actions.reset(current_episode)
        if requirements:
            await self.backend.subscribe([requirement.stream for requirement in requirements])
        return info

    async def subscribe(
        self,
        streams: Sequence[str | StreamRequirement],
    ) -> dict[str, Any]:
        requirements = tuple(
            stream if isinstance(stream, StreamRequirement) else StreamRequirement(stream) for stream in streams
        )
        result = await self.backend.subscribe([requirement.stream for requirement in requirements])
        self.observations.configure(requirements)
        return result

    async def poll(
        self,
        stream: str,
        *,
        after_seq: int | None = None,
        sim_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        return await self.backend.poll(stream, after_seq=after_seq, sim_ts=sim_ts)

    async def get_latest(self, stream: str) -> dict[str, Any] | None:
        return await self.backend.get_latest(stream)

    async def get_latest_before(self, stream: str, sim_ts: float) -> dict[str, Any] | None:
        return await self.backend.get_latest(stream, sim_ts=sim_ts)

    async def snapshot(self, *, sim_ts: float | None = None) -> ObservationSnapshot:
        return await self.observations.assemble(sim_ts)

    async def submit_action(
        self,
        action: Mapping[str, Any],
        *,
        issued_ts: float | None = None,
        apply_after: float | None = None,
        expires_at: float | None = None,
        hold: bool = True,
        seq: int | None = None,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        return await self.actions.submit(
            action,
            issued_ts=issued_ts,
            apply_after=apply_after,
            expires_at=expires_at,
            hold=hold,
            seq=seq,
            request_id=request_id,
        )

    async def get_stream_metrics(self) -> dict[str, Any]:
        metrics = await self.backend.get_metrics()
        runtime = metrics.get("runtime", {})
        return {
            "episode_id": metrics.get("episode_id"),
            "sim_ts": metrics.get("sim_ts"),
            "streams": runtime.get("streams", {}),
            "buffers": metrics.get("streams", {}),
        }

    async def get_result(self) -> dict[str, Any]:
        return await self.backend.get_result()

    async def close(self) -> None:
        await self.backend.close()

    async def __aenter__(self) -> AsyncMuxInterface:
        return await self.connect()

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        await self.close()
