"""Bind one RoboDojo scene to independently controlled environment slots."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from async_benchmark.profile_loader import AsyncProfile
from async_benchmark.robodojo_runtime import _control_period, _task_result
from async_runtime.adapters import (
    ActionAdapter,
    CanonicalJointMapper,
    RenderAdapter,
    SensorAdapter,
    TaskAdapter,
    TaskStatus,
)
from async_runtime.clock import DeterministicClock
from async_runtime.episode import AsyncEpisodeRuntime, EpisodeState
from async_runtime.multi_environment import MultiEnvironmentRuntime
from async_server.recording import RoboDojoVideoRecorder


@dataclass(frozen=True, slots=True)
class ParallelRoboDojoRuntimeBundle:
    runtime: MultiEnvironmentRuntime
    task: TaskAdapter
    sensors: SensorAdapter
    actions: tuple[ActionAdapter, ...]
    render: RenderAdapter


def build_parallel_robodojo_runtime(
    env: Any,
    profile: AsyncProfile,
    *,
    meta_control_factory: Any = None,
    reset_timeout_s: float = 900.0,
) -> ParallelRoboDojoRuntimeBundle:
    """Keep model inference external; only the owner thread accesses RoboDojo."""
    if env.num_envs < 2:
        raise ValueError("parallel RoboDojo runtime requires at least two environments")
    if "proprio.canonical_joint_state" not in profile.streams:
        raise ValueError("ManiMux controller requires proprio.canonical_joint_state in the profile")
    control_dt_s = _control_period(env, profile.clock.physics_dt_s)
    control_dt_ns = round(control_dt_s * 1e9)
    control_elapsed_ns = 0
    mapper = CanonicalJointMapper(env.robot_manager)
    task = TaskAdapter(env)
    render = RenderAdapter(env.obs_manager)
    recorders = tuple(RoboDojoVideoRecorder(env.obs_manager.collect_freq, env_index=i) for i in range(env.num_envs))
    results: list[dict[str, Any] | None] = [None] * env.num_envs
    initial_status = TaskStatus(
        (0.0,) * env.num_envs,
        (0.0,) * env.num_envs,
        (False,) * env.num_envs,
        (False,) * env.num_envs,
        (0,) * env.num_envs,
    )
    capture_indices: tuple[int, ...] = ()
    physical_capture_ts = 0.0

    def record(observations: Any) -> None:
        for index in capture_indices:
            recorders[index].record(observations)

    sensors = SensorAdapter(
        env.obs_manager,
        render_adapter=render,
        stream_extractors={"proprio.canonical_joint_state": mapper.state_payload},
        on_vision_snapshot=record,
    )
    captures: dict[str, Any] = {}

    def producer(index: int):
        def capture(stream: str, ts: float) -> Any:
            del ts
            # Due events sample the current post-step scene; packets retain their nominal times.
            if stream not in captures:
                captures[stream] = sensors.capture(stream, physical_capture_ts)
            return {index: captures[stream][index]}

        return capture

    runtimes: list[AsyncEpisodeRuntime] = []
    actions: list[ActionAdapter] = []

    def task_result(index: int, status: TaskStatus) -> dict[str, Any]:
        single = TaskStatus(
            rewards=(status.rewards[index],),
            scores=(status.scores[index],),
            done=(status.done[index],),
            success=(status.success[index],),
            action_count=(status.action_count[index],),
        )
        result = _task_result(
            single,
            {
                "success_rate": float(status.success[index]),
                "mean_score": status.scores[index],
                "completed_envs": int(status.done[index]),
            },
        )
        result["details"] = {str(index): result["details"]["0"]}
        result.update(env_index=index, evaluation_dt_s=control_dt_s, evaluation_steps=status.action_count[index])
        return result

    def result_provider(index: int):
        def result() -> dict[str, Any]:
            if runtimes[index].state == EpisodeState.READY:
                return task_result(index, initial_status)
            frozen = results[index]
            if frozen is None:
                return task_result(index, task.status())
            return {**frozen, "videos": recorders[index].finish(bool(frozen["success_rate"]))}

        return result

    for index in range(env.num_envs):
        capture = producer(index)
        runtime = profile.create_runtime({stream: capture for stream in profile.streams}, clock=DeterministicClock())
        action = ActionAdapter(
            env,
            env_idx_list=[index],
            meta_control_factory=meta_control_factory,
            canonical_mapper=mapper,
        )
        runtime.set_command_handlers(mapper.group_dims, action.apply_command, action.release_command)
        runtime.add_reset_handler(action.reset)
        runtime.set_result_provider(result_provider(index))
        runtime.add_close_handler(recorders[index].abort)
        runtimes.append(runtime)
        actions.append(action)

    def reset_batch(seeds: tuple[int, ...]) -> None:
        nonlocal control_elapsed_ns, capture_indices
        for recorder in recorders:
            recorder.abort()
        task.reset(seed=list(seeds))
        sensors.reset()
        captures.clear()
        capture_indices = ()
        control_elapsed_ns = 0
        results[:] = [None] * env.num_envs
        for index, runtime in enumerate(runtimes):
            recorders[index].start(runtime.recording_directory)

    def physics_step(sim_ts: float, dt: float, active: tuple[int, ...]) -> None:
        nonlocal control_elapsed_ns, capture_indices, physical_capture_ts
        capture_indices = active
        physical_capture_ts = sim_ts
        captures.clear()
        controls: list[Any] = [[] for _ in range(env.num_envs)]
        has_control = False
        for index in active:
            control = actions[index].prepare_control()
            if control is not None:
                controls[index] = control
                has_control = True
        if has_control:
            env.robot_manager.control_robot(meta_control_list=controls)
        env.sim_step(render=False)
        for index in active:
            actions[index].complete_step(dt)
        control_elapsed_ns += round(dt * 1e9)
        if control_elapsed_ns >= control_dt_ns:
            control_elapsed_ns -= control_dt_ns
            status = task.control_step_complete(active)
            for index in active:
                if status.done[index]:
                    runtimes[index].mark_done(status.success[index])
                    actions[index].release_command()
                    results[index] = task_result(index, status)

    coordinator = MultiEnvironmentRuntime(
        runtimes,
        clock=profile.clock.create(),
        reset_batch=reset_batch,
        physics_step=physics_step,
        close=getattr(env, "close", None),
        reset_timeout_s=reset_timeout_s,
    )
    return ParallelRoboDojoRuntimeBundle(coordinator, task, sensors, tuple(actions), render)
