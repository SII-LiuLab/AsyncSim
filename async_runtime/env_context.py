"""Mutable state owned by exactly one PhysicsScene/episode pairing."""

from dataclasses import dataclass, field
from typing import Any

from async_runtime.clock import DeterministicClock
from async_runtime.env_execution_gate import EnvExecutionGate
from async_runtime.episode import AsyncEpisodeRuntime


@dataclass(slots=True)
class EnvContext:
    env_index: int
    scene_path: str
    scene_id: int
    runtime: AsyncEpisodeRuntime
    action_adapter: Any = None
    state_adapter: Any = None
    gate: EnvExecutionGate = field(init=False)
    physics_step_id: int = 0
    generation: int = 0
    next_wall_tick: float | None = None
    error: str | None = None

    def __post_init__(self):
        if not isinstance(self.runtime.clock, DeterministicClock):
            raise ValueError("scene clocks must be explicitly step-driven; pacing belongs to MultiSceneStepper")
        self.gate = EnvExecutionGate(self.env_index, boundary_ready=lambda: self.runtime._prepared_tick is None)
        if self.action_adapter is not None and hasattr(self.action_adapter, "set_scene_step_provider"):
            self.action_adapter.set_scene_step_provider(lambda: self.physics_step_id)

    @property
    def sim_ts(self) -> float:
        return self.runtime.clock.now()

    def reset(self, *, generation=None, **kwargs):
        generation = self.generation + 1 if generation is None else generation
        if isinstance(generation, bool) or not isinstance(generation, int) or generation <= self.generation:
            raise ValueError("generation must increase on reset")
        info = self.runtime.reset(**kwargs)
        self.generation = generation
        self.physics_step_id = 0
        self.next_wall_tick = None
        self.error = None
        self.gate.reset(info.episode_id, self.generation)
        return info
