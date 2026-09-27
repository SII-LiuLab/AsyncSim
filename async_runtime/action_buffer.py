"""支持保持和过期语义的时间戳感知动作队列。"""

from __future__ import annotations

from dataclasses import dataclass
import math

from async_runtime.packet import ActionPacket, DuplicateSequenceError


@dataclass(frozen=True, slots=True)
class ActionBufferStats:
    submitted: int
    duplicate: int
    expired: int
    applied: int
    rejected_stale: int

    def to_dict(self) -> dict[str, int]:
        return {
            "submitted": self.submitted,
            "duplicate": self.duplicate,
            "expired": self.expired,
            "applied": self.applied,
            "rejected_stale": self.rejected_stale,
        }


class StaleActionError(ValueError):
    """动作序列早于最近提交动作时抛出。"""


class ActionBuffer:
    """使用 FIFO 或最新动作优先语义对动作进行排队。"""

    POLICIES = frozenset({"fifo", "latest_wins"})

    def __init__(self, episode_id: str | None = None, policy: str = "latest_wins"):
        if policy not in self.POLICIES:
            raise ValueError(f"policy must be one of {sorted(self.POLICIES)}")
        if episode_id is not None and (not isinstance(episode_id, str) or not episode_id.strip()):
            raise ValueError("episode_id must be a non-empty string or None")
        self.episode_id = episode_id
        self.policy = policy
        self._pending: list[ActionPacket] = []
        self._seen: dict[int, ActionPacket] = {}
        self._last_submitted_seq: int | None = None
        self._last_valid: ActionPacket | None = None
        self._submitted = 0
        self._duplicate = 0
        self._expired = 0
        self._applied = 0
        self._rejected_stale = 0

    def submit(self, packet: ActionPacket) -> bool:
        """提交动作；重复提交相同动作时返回 ``False``。"""
        if self.episode_id is not None and packet.episode_id != self.episode_id:
            raise ValueError(f"action episode {packet.episode_id!r} does not match {self.episode_id!r}")
        if self.episode_id is None:
            self.episode_id = packet.episode_id

        existing = self._seen.get(packet.seq)
        if existing is not None:
            if existing != packet:
                raise DuplicateSequenceError(f"action sequence {packet.seq} was reused")
            self._duplicate += 1
            return False
        if self._last_submitted_seq is not None and packet.seq < self._last_submitted_seq:
            self._rejected_stale += 1
            raise StaleActionError(f"action sequence {packet.seq} is older than {self._last_submitted_seq}")

        self._seen[packet.seq] = packet
        self._last_submitted_seq = packet.seq
        self._submitted += 1
        if self.policy == "latest_wins":
            self._pending = [pending for pending in self._pending if pending.seq > packet.seq]
        self._pending.append(packet)
        self._pending.sort(key=lambda item: (item.apply_after, item.seq))
        return True

    def consume(self, now: float) -> ActionPacket | None:
        """返回应在 ``now`` 应用的动作或当前保持的动作。"""
        now = self._finite(now, "now")
        self.expire(now)
        ready = self._pop_ready(now)
        if ready is not None:
            self._applied += 1
            if ready.hold:
                self._last_valid = ready
            else:
                self._last_valid = None
            return ready
        if self._last_valid is not None:
            return self._last_valid
        return None

    def pending(self) -> tuple[ActionPacket, ...]:
        return tuple(self._pending)

    def held(self) -> ActionPacket | None:
        return self._last_valid

    def expire(self, now: float) -> int:
        """移除已过期的待执行及保持动作，并返回移除数量。"""
        now = self._finite(now, "now")
        removed = 0
        retained = []
        for packet in self._pending:
            if self._is_expired(packet, now):
                self._expired += 1
                removed += 1
            else:
                retained.append(packet)
        self._pending = retained
        if self._last_valid is not None and self._is_expired(self._last_valid, now):
            self._last_valid = None
            self._expired += 1
            removed += 1
        return removed

    def stats(self) -> ActionBufferStats:
        return ActionBufferStats(
            submitted=self._submitted,
            duplicate=self._duplicate,
            expired=self._expired,
            applied=self._applied,
            rejected_stale=self._rejected_stale,
        )

    def reset(self, episode_id: str | None = None) -> None:
        self.episode_id = episode_id
        self._pending.clear()
        self._seen.clear()
        self._last_submitted_seq = None
        self._last_valid = None
        self._submitted = 0
        self._duplicate = 0
        self._expired = 0
        self._applied = 0
        self._rejected_stale = 0

    def _pop_ready(self, now: float) -> ActionPacket | None:
        if not self._pending:
            return None
        if self.policy == "fifo":
            candidate = self._pending[0]
            if candidate.apply_after > now:
                return None
            self._pending.pop(0)
            return candidate

        ready = [packet for packet in self._pending if packet.apply_after <= now]
        if not ready:
            return None
        candidate = max(ready, key=lambda packet: packet.seq)
        self._pending = [packet for packet in self._pending if packet.seq > candidate.seq]
        return candidate

    @staticmethod
    def _is_expired(packet: ActionPacket, now: float) -> bool:
        return packet.expires_at is not None and now >= packet.expires_at

    @staticmethod
    def _finite(value: float, name: str) -> float:
        value = float(value)
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return value
