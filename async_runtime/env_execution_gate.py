"""Scene-local handoff permissions. Accessed exclusively by the simulator owner."""

from dataclasses import dataclass
from enum import StrEnum
import math


@dataclass(frozen=True, slots=True)
class RequestIdentity:
    env_index: int
    episode_id: str
    generation: int
    request_id: str

    def __post_init__(self):
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in (self.env_index, self.generation)):
            raise ValueError("env_index and generation must be non-negative integers")
        if any(not isinstance(v, str) or not v.strip() for v in (self.episode_id, self.request_id)):
            raise ValueError("episode_id and request_id must be non-empty")


class GateState(StrEnum):
    RUNNABLE = "runnable"
    HANDOFF = "handoff"
    STOPPED = "stopped"
    FAILED = "failed"


class EnvExecutionGate:
    def __init__(self, env_index: int, *, handoff_timeout_s: float = 10.0, boundary_ready=lambda: True):
        if not math.isfinite(handoff_timeout_s) or handoff_timeout_s <= 0:
            raise ValueError("handoff_timeout_s must be finite and positive")
        self.env_index = env_index
        self.handoff_timeout_s = handoff_timeout_s
        self.generation = 0
        self.episode_id = None
        self.state = GateState.STOPPED
        self.pending: RequestIdentity | None = None
        self.deadline = None
        self.reason = None
        self.revision = 0
        self.queued = False
        self._boundary_ready = boundary_ready

    def reset(self, episode_id: str, generation: int) -> None:
        RequestIdentity(self.env_index, episode_id, generation, "reset")
        if self.episode_id is not None and generation <= self.generation:
            raise ValueError("generation must increase on reset")
        self.episode_id, self.generation = episode_id, generation
        self.pending = self.deadline = self.reason = None
        self.queued = False
        self.state = GateState.RUNNABLE
        self.revision += 1

    @property
    def runnable(self) -> bool:
        return self.state == GateState.RUNNABLE

    def matches(self, identity: RequestIdentity) -> bool:
        return (identity.env_index, identity.episode_id, identity.generation) == (
            self.env_index,
            self.episode_id,
            self.generation,
        )

    def begin(self, identity: RequestIdentity, wall_now: float, *, queue_timeout_s=None) -> bool:
        if not self._boundary_ready():
            raise RuntimeError("handoff must begin at a completed scene boundary")
        if not math.isfinite(wall_now):
            raise ValueError("wall time must be finite")
        if queue_timeout_s is not None and (not math.isfinite(queue_timeout_s) or queue_timeout_s <= 0):
            raise ValueError("queue timeout must be finite and positive")
        if not self.matches(identity):
            raise ValueError("request identity does not match current environment")
        if self.state == GateState.HANDOFF and self.pending == identity:
            return False
        if not self.runnable:
            raise RuntimeError(f"environment gate is {self.state}")
        self.pending = identity
        self.queued = queue_timeout_s is not None
        self.deadline = wall_now + (queue_timeout_s if self.queued else self.handoff_timeout_s)
        self.state = GateState.HANDOFF
        self.revision += 1
        return True

    def dispatch(self, identity: RequestIdentity, wall_now: float) -> bool:
        self.check_timeout(wall_now)
        if self.state != GateState.HANDOFF or self.pending != identity or not self.queued:
            return False
        self.queued = False
        self.deadline = wall_now + self.handoff_timeout_s
        return True

    def forwarded(self, identity: RequestIdentity, wall_now: float) -> bool:
        self.check_timeout(wall_now)
        if self.state != GateState.HANDOFF or identity != self.pending:
            return False
        self.pending = self.deadline = None
        self.queued = False
        self.state = GateState.RUNNABLE
        self.revision += 1
        return True

    def fail(self, identity: RequestIdentity, reason: str) -> bool:
        if self.state != GateState.HANDOFF or identity != self.pending:
            return False
        self.stop(reason, failed=True)
        return True

    def check_timeout(self, wall_now: float) -> bool:
        if self.state == GateState.HANDOFF and wall_now >= self.deadline:
            self.stop("handoff_queue_timeout" if self.queued else "handoff_timeout", failed=True)
            return True
        return False

    def stop(self, reason: str, *, failed: bool = False) -> None:
        self.state = GateState.FAILED if failed else GateState.STOPPED
        self.reason = reason
        self.pending = self.deadline = None
        self.queued = False
        self.revision += 1
