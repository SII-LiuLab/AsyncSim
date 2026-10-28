"""Owner-thread, bounded batching of already-visible per-environment requests."""

from collections import OrderedDict
from dataclasses import dataclass
import itertools
import math

from async_runtime.env_execution_gate import RequestIdentity


@dataclass(frozen=True, slots=True)
class EnvRequest:
    identity: RequestIdentity
    payload: object
    queued_wall: float


@dataclass(frozen=True, slots=True)
class RequestBatch:
    batch_id: str
    members: tuple[EnvRequest, ...]


class EnvRequestScheduler:
    def __init__(self, contexts, *, max_batch_size=8, max_wait_s=0.002, capacity=64):
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in (max_batch_size, capacity)):
            raise ValueError("batch size and capacity must be positive integers")
        if not math.isfinite(max_wait_s) or max_wait_s < 0:
            raise ValueError("max_wait_s must be finite and non-negative")
        self.contexts = {c.env_index: c for c in contexts}
        self.max_batch_size, self.max_wait_s, self.capacity = max_batch_size, max_wait_s, capacity
        self.pending = OrderedDict()
        self.inflight = {}
        self.forwarded = set()
        self._active_by_env = {}
        self._seen = set()
        self._ids = itertools.count(1)

    def enqueue(self, request: EnvRequest):
        identity = request.identity
        context = self.contexts[identity.env_index]
        if not context.gate.matches(identity):
            raise ValueError("stale request generation or episode")
        if identity in self._seen:
            return "duplicate"
        if identity.env_index in self._active_by_env:
            raise RuntimeError("environment already has an outstanding request")
        if len(self._active_by_env) >= self.capacity:
            raise BufferError("request scheduler is full")
        context.gate.begin(identity, request.queued_wall)
        self.pending[identity] = request
        self._active_by_env[identity.env_index] = identity
        self._seen.add(identity)
        return "queued"

    def take_batch(self, wall_now):
        self.expire(wall_now)
        if not self.pending:
            return None
        oldest = next(iter(self.pending.values()))
        if len(self.pending) < self.max_batch_size and wall_now - oldest.queued_wall < self.max_wait_s:
            return None
        members = tuple(self.pending.popitem(last=False)[1] for _ in range(min(len(self.pending), self.max_batch_size)))
        batch = RequestBatch(f"batch-{next(self._ids)}", members)
        self.inflight[batch.batch_id] = batch
        return batch

    def mark_forwarded(self, batch_id, wall_now):
        batch = self.inflight.get(batch_id)
        if batch is None:
            return ()
        accepted = []
        for member in batch.members:
            if self.contexts[member.identity.env_index].gate.forwarded(member.identity, wall_now):
                accepted.append(member.identity)
        self.forwarded.add(batch_id)
        return tuple(accepted)

    def resolve(self, batch_id, responses):
        if batch_id not in self.inflight:
            return {}
        if batch_id not in self.forwarded:
            raise RuntimeError("result arrived without transport send acknowledgement")
        batch = self.inflight[batch_id]
        if len(responses) != len(batch.members):
            raise ValueError("backend response count does not match immutable batch member table")
        routed = {}
        for member, response in zip(batch.members, responses):
            identity = member.identity
            context = self.contexts[identity.env_index]
            if context.gate.matches(identity) and context.gate.runnable:
                routed[identity] = response
        self._retire(batch)
        return routed

    def fail(self, batch_id, reason):
        batch = self.inflight.get(batch_id)
        if batch is None:
            return False
        for member in batch.members:
            context = self.contexts[member.identity.env_index]
            if context.gate.matches(member.identity) and self._active_by_env.get(context.env_index) == member.identity:
                context.gate.stop(reason, failed=True)
        self._retire(batch)
        return True

    def _retire(self, batch):
        self.inflight.pop(batch.batch_id)
        self.forwarded.discard(batch.batch_id)
        for member in batch.members:
            i = member.identity.env_index
            if self._active_by_env.get(i) == member.identity:
                self._active_by_env.pop(i)

    def expire(self, wall_now):
        for context in self.contexts.values():
            context.gate.check_timeout(wall_now)
        for identity in tuple(self.pending):
            context = self.contexts[identity.env_index]
            if not context.gate.matches(identity) or context.gate.pending != identity:
                self.pending.pop(identity)
                if self._active_by_env.get(identity.env_index) == identity:
                    self._active_by_env.pop(identity.env_index)

    def reset(self):
        self.pending.clear()
        self.inflight.clear()
        self.forwarded.clear()
        self._active_by_env.clear()
        self._seen.clear()
