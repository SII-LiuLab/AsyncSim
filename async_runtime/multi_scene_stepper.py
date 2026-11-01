"""One simulator owner, multiple independently due PhysX scenes. No global step."""

from collections.abc import Callable, Sequence
import math
import threading
import time

from async_runtime.env_context import EnvContext
from async_runtime.episode import EpisodeState


class MultiSceneStepper:
    def __init__(
        self,
        contexts: Sequence[EnvContext],
        physics,
        *,
        realtime: bool = False,
        speed_factor: float = 1.0,
        wall_clock: Callable[[], float] = time.monotonic,
    ):
        self.contexts = tuple(contexts)
        if not self.contexts or len({c.env_index for c in self.contexts}) != len(self.contexts):
            raise ValueError("contexts must contain unique environments")
        if len({c.scene_id for c in self.contexts}) != len(self.contexts):
            raise ValueError("each environment must own a distinct PhysicsScene")
        if not math.isfinite(speed_factor) or speed_factor <= 0:
            raise ValueError("speed_factor must be finite and positive")
        self.physics = physics
        self.realtime, self.speed_factor = realtime, speed_factor
        self.wall_clock = wall_clock
        self._owner = threading.get_ident()
        self._cursor = 0
        self._revisions = {}

    def assert_owner(self):
        if threading.get_ident() != self._owner:
            raise RuntimeError("PhysicsScene access must run on the simulator owner thread")

    def tick(self) -> dict[int, list]:
        self.assert_owner()
        packets = {}
        order = self.contexts[self._cursor :] + self.contexts[: self._cursor]
        self._cursor = (self._cursor + 1) % len(self.contexts)
        # Service ACKs received during a slow peer tick before expiring them.
        timeout_now = self.wall_clock()
        for context in order:
            now = self.wall_clock()
            gate = context.gate
            gate.check_timeout(timeout_now)
            if not gate.runnable or context.runtime.state not in {
                EpisodeState.READY,
                EpisodeState.RUNNING,
                EpisodeState.SAFE_HOLD,
            }:
                context.next_wall_tick = None
                continue
            # A resume never replays ticks missed during handoff, even if no tick
            # call happened while paused (begin/forwarded may share one RPC turn).
            if self._revisions.get(context.env_index) != gate.revision:
                context.next_wall_tick = now
                self._revisions[context.env_index] = gate.revision
            if self.realtime and context.next_wall_tick is not None and now + 1e-12 < context.next_wall_tick:
                continue
            dt = context.runtime.physics_dt
            scheduled_wall = now if context.next_wall_tick is None else context.next_wall_tick
            try:
                phase = context.runtime.prepare_tick(dt, defer_clock=True)
                if phase is None:
                    continue
                sim_ts, _ = phase
                if context.action_adapter is not None:
                    context.action_adapter.prepare_physics(sim_ts, dt)
                if context.state_adapter is not None:
                    context.state_adapter.write(context.env_index)
                self.physics.step(context.scene_id, dt, sim_ts - dt)
                context.physics_step_id += 1
                context.runtime.confirm_physics_tick()
                if context.state_adapter is not None:
                    context.state_adapter.after_fetch(context.env_index, dt)
                if context.action_adapter is not None:
                    context.action_adapter.complete_physics(sim_ts, dt)
                packets[context.env_index] = context.runtime.complete_tick()
                if context.runtime.state not in {EpisodeState.RUNNING, EpisodeState.SAFE_HOLD}:
                    gate.stop("episode_complete")
            except Exception as exc:
                context.error = f"{type(exc).__name__}: {exc}"
                gate.stop(context.error, failed=True)
            after_step = self.wall_clock()
            next_due = scheduled_wall + dt / self.speed_factor
            context.next_wall_tick = next_due if next_due >= after_step else after_step + dt / self.speed_factor
        return packets

    def sleep_duration(self, maximum: float = 0.001) -> float:
        """Central pacing hint. Caller can service commands instead of sleeping."""
        if not self.realtime:
            return 0.0
        deadlines = [c.next_wall_tick for c in self.contexts if c.gate.runnable and c.next_wall_tick is not None]
        return maximum if not deadlines else max(0.0, min(maximum, min(deadlines) - self.wall_clock()))
