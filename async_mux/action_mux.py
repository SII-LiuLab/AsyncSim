"""为策略动作分配序列号和仿真时间戳。"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

from async_mux.audit import ActionAudit, AuditRecorder
from async_mux.backend import AsyncSimBackend
from async_runtime.packet import ActionPacket


class ActionMux:
    """只通过 AsyncSim 接口提交带完整时间语义的动作。"""

    def __init__(self, backend: AsyncSimBackend, audit: AuditRecorder):
        self.backend = backend
        self.audit_recorder = audit
        self.episode_id: str | None = None
        self._next_seq = 0

    def reset(self, episode_id: str) -> None:
        self.episode_id = episode_id
        self._next_seq = 0

    async def submit(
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
        episode_id = self._require_episode()
        if issued_ts is None:
            issued_ts = await self._current_sim_ts(episode_id)
        issued_ts = self._timestamp(issued_ts, "issued_ts")
        apply_after = issued_ts if apply_after is None else self._timestamp(apply_after, "apply_after")
        if expires_at is not None:
            expires_at = self._timestamp(expires_at, "expires_at")
        if seq is None:
            seq = self._next_seq
            self._next_seq += 1
        elif isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
            raise ValueError("seq must be a non-negative integer")
        else:
            self._next_seq = max(self._next_seq, seq + 1)
        packet = ActionPacket(
            episode_id=episode_id,
            seq=seq,
            issued_ts=issued_ts,
            apply_after=apply_after,
            expires_at=expires_at,
            action=action,
            hold=hold,
        )
        try:
            ack = await self.backend.submit_action(packet, request_id=request_id)
        except Exception as exc:
            self.audit_recorder.record_action(
                ActionAudit(
                    episode_id=episode_id,
                    seq=seq,
                    issued_ts=issued_ts,
                    apply_after=apply_after,
                    expires_at=expires_at,
                    accepted=False,
                    request_id=request_id,
                    reason=str(exc),
                )
            )
            raise
        self.audit_recorder.record_action(
            ActionAudit(
                episode_id=episode_id,
                seq=seq,
                issued_ts=issued_ts,
                apply_after=apply_after,
                expires_at=expires_at,
                accepted=bool(ack.get("accepted")),
                request_id=ack.get("request_id"),
                reason=str(ack.get("reason", "")),
            )
        )
        return ack

    async def _current_sim_ts(self, episode_id: str) -> float:
        health = await self.backend.health()
        episode = health.get("episode")
        if not isinstance(episode, Mapping) or episode.get("episode_id") != episode_id:
            raise RuntimeError("server episode does not match ActionMux episode")
        return self._timestamp(episode.get("sim_ts"), "sim_ts")

    def _require_episode(self) -> str:
        if self.episode_id is None:
            raise RuntimeError("reset must bind ActionMux to an episode")
        return self.episode_id

    @staticmethod
    def _timestamp(value: Any, name: str) -> float:
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be a finite non-negative number")
        return value
