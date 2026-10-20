"""Coordinate independent episodes around one owner-thread physics step."""

from __future__ import annotations

from collections.abc import Callable, Sequence
import math
import time
from typing import Any

from async_runtime.clock import DeterministicClock, SimClock
from async_runtime.episode import AsyncEpisodeRuntime, EpisodeState


class MultiEnvironmentRuntime:
    """Fixed batches: collect all resets, reset once, then step all slots once."""

    ACTIVE_STATES = frozenset({EpisodeState.READY, EpisodeState.RUNNING, EpisodeState.SAFE_HOLD})

    def __init__(
        self,
        environments: Sequence[AsyncEpisodeRuntime],
        *,
        clock: SimClock,
        reset_batch: Callable[[tuple[int, ...]], None],
        physics_step: Callable[[float, float, tuple[int, ...]], None],
        close: Callable[[], None] | None = None,
        reset_timeout_s: float = 900.0,
    ) -> None:
        self.environments = tuple(environments)
        if not self.environments or len({id(item) for item in self.environments}) != len(self.environments):
            raise ValueError("environments must be non-empty and distinct")
        self.physics_dt = self.environments[0].physics_dt
        if any(item.physics_dt != self.physics_dt for item in self.environments):
            raise ValueError("all environments must use the same physics interval")
        if any(not isinstance(item.clock, DeterministicClock) for item in self.environments):
            raise ValueError("environment clocks must be deterministic mirrors of the coordinator clock")
        if len({id(clock), *(id(item.clock) for item in self.environments)}) != len(self.environments) + 1:
            raise ValueError("each environment and the coordinator must have a distinct clock")
        if not math.isfinite(reset_timeout_s) or reset_timeout_s <= 0:
            raise ValueError("reset_timeout_s must be positive")
        self.clock = clock
        self._reset_batch = reset_batch
        self._physics_step = physics_step
        self._close = close
        self.reset_timeout_s = reset_timeout_s
        self._pending: dict[int, int] = {}
        self._owners: dict[int, str] = {}
        self._batch_started = False
        self._generation = 0
        self._waiting_since: float | None = None
        self.preparation_error: str | None = None
        self.preparation_exception: Exception | None = None
        self._closed = False

    @property
    def num_envs(self) -> int:
        return len(self.environments)

    def environment(self, env_index: int) -> AsyncEpisodeRuntime:
        if isinstance(env_index, bool) or not isinstance(env_index, int) or not 0 <= env_index < self.num_envs:
            raise ValueError(f"env_index must be an integer in [0, {self.num_envs})")
        return self.environments[env_index]

    @property
    def should_tick(self) -> bool:
        if self._waiting_since is not None and time.monotonic() - self._waiting_since > self.reset_timeout_s:
            self._abort_preparation("timed out waiting for all environment reset requests")
        return self._batch_started and any(item.state in self.ACTIVE_STATES for item in self.environments)

    def _abort_preparation(self, error: str, exception: Exception | None = None) -> None:
        self.preparation_error = error
        self.preparation_exception = exception
        self._pending.clear()
        self._waiting_since = None
        self._batch_started = False

    def reset_environment(
        self,
        env_index: int,
        *,
        session_id: str,
        seed: int | None = None,
        episode_id: str | None = None,
        recording_directory: str | None = None,
    ) -> dict[str, Any]:
        runtime = self.environment(env_index)
        owner = self._owners.get(env_index)
        if owner is not None and owner != session_id:
            raise RuntimeError(f"environment {env_index} is owned by another session")
        batch_active = self.should_tick
        if self._batch_started and batch_active:
            raise RuntimeError("cannot reset an environment while the shared batch is active")
        if env_index in self._pending:
            raise RuntimeError("environment already has a pending reset")
        generation = self._generation if self._pending else self._generation + 1
        selected_id = episode_id or f"batch-{generation:06d}-env-{env_index}"
        if any(other is not runtime and other.episode_id == selected_id for other in self.environments):
            raise ValueError("episode_id must be unique across environments")
        if not self._pending:
            self._batch_started = False
            self._generation += 1
            self.preparation_error = None
            self.preparation_exception = None
            self._waiting_since = time.monotonic()
        self._owners[env_index] = session_id
        self._pending[env_index] = 0 if seed is None else seed
        try:
            runtime.reset(
                seed=seed,
                episode_id=selected_id,
                recording_directory=recording_directory,
            )
            if len(self._pending) == self.num_envs:
                seeds = tuple(self._pending[index] for index in range(self.num_envs))
                self._reset_batch(seeds)
                self.clock.reset(0.0)
                self._pending.clear()
                self._waiting_since = None
                self._batch_started = True
        except Exception as exc:
            self._abort_preparation(f"{type(exc).__name__}: {exc}", exc)
            if owner is None:
                self._owners.pop(env_index, None)
            raise
        return {**runtime.info().to_dict(), "env_index": env_index}

    def release_environment(self, env_index: int, session_id: str) -> None:
        if self._owners.get(env_index) != session_id:
            return
        self._owners.pop(env_index)
        if env_index in self._pending:
            self._abort_preparation(f"batch reset cancelled: environment {env_index} disconnected")
        elif self._batch_started:
            runtime = self.environment(env_index)
            if runtime.state == EpisodeState.READY:
                runtime.start()
            runtime.safe_hold()

    def tick(self) -> None:
        if not self.should_tick:
            return
        active = tuple(index for index, item in enumerate(self.environments) if item.state in self.ACTIVE_STATES)
        self.clock.advance(self.physics_dt)
        sim_ts = self.clock.now()
        for index in active:
            self.environments[index].begin_tick(self.physics_dt, sim_ts=sim_ts)
        self._physics_step(sim_ts, self.physics_dt, active)
        for index in active:
            self.environments[index].complete_tick(sim_ts)

    def safe_hold(self) -> None:
        for item in self.environments:
            if item.episode_id is not None:
                item.safe_hold()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        first_error: Exception | None = None
        handlers = [item.close for item in self.environments]
        if self._close is not None:
            handlers.append(self._close)
        for handler in handlers:
            try:
                handler()
            except Exception as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error
