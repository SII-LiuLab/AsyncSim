"""将已构造的 RoboDojo task 环境绑定到 profile 驱动的异步 runtime。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from async_benchmark.profile_loader import AsyncProfile
from async_runtime.adapters import (
    ActionAdapter,
    ActionConverter,
    CanonicalJointMapper,
    RenderAdapter,
    RoboDojoActionConverter,
    SensorAdapter,
    TaskAdapter,
    TaskStatus,
)
from async_runtime.episode import AsyncEpisodeRuntime, EpisodeState

SeedTransform = Callable[[int | None, int], Any]


@dataclass(frozen=True, slots=True)
class RoboDojoRuntimeBundle:
    runtime: AsyncEpisodeRuntime
    task: TaskAdapter
    sensors: SensorAdapter
    actions: ActionAdapter
    render: RenderAdapter


def build_robodojo_runtime(
    env: Any,
    profile: AsyncProfile,
    *,
    env_idx_list: Sequence[int] | None = None,
    action_converter: ActionConverter | None = None,
    meta_control_factory: Callable[[dict[str, Any]], Any] | None = None,
    seed_transform: SeedTransform | None = None,
    controller: str = "legacy",
) -> RoboDojoRuntimeBundle:
    """绑定观测、动作、任务结束和结果读取，且不让策略接触 ``env``。"""
    obs_manager = getattr(env, "obs_manager", None)
    if obs_manager is None:
        raise TypeError("RoboDojo environment must provide obs_manager")
    render = RenderAdapter(obs_manager)
    if controller not in {"legacy", "manimux"}:
        raise ValueError("controller must be legacy or manimux")
    mapper = CanonicalJointMapper(env.robot_manager) if controller == "manimux" else None
    if mapper is not None and "proprio.canonical_joint_state" not in profile.streams:
        raise ValueError("ManiMux controller requires proprio.canonical_joint_state in the profile")
    sensors = SensorAdapter(
        obs_manager,
        env_idx_list=env_idx_list,
        render_adapter=render,
        stream_extractors=(
            {"proprio.canonical_joint_state": mapper.state_payload} if mapper is not None else None
        ),
    )
    runtime = profile.create_runtime({stream: sensors.capture for stream in profile.streams})
    task = TaskAdapter(env)
    if controller == "legacy" and action_converter is None and callable(getattr(env, "convert_policy_action", None)):
        action_converter = RoboDojoActionConverter(env)
    if controller == "manimux" and action_converter is not None:
        raise ValueError("canonical controller cannot use a legacy action converter")

    def action_complete(indices: tuple[int, ...]) -> None:
        status = task.action_applied(indices)
        if status.done and all(status.done) and runtime.state in {EpisodeState.RUNNING, EpisodeState.SAFE_HOLD}:
            runtime.mark_done(all(status.success))

    actions = ActionAdapter(
        env,
        env_idx_list=env_idx_list,
        converter=action_converter,
        meta_control_factory=meta_control_factory,
        on_action_complete=action_complete,
        canonical_mapper=mapper,
    )
    actions.bind(runtime)
    runtime.set_status_provider(actions.status)

    def reset_task() -> None:
        seed = runtime.seed
        if seed_transform is not None:
            seed = seed_transform(seed, task.num_envs)
        task.reset(seed=seed)
        sensors.reset()

    runtime.add_reset_handler(reset_task)
    runtime.set_result_provider(lambda: _task_result(task.status(), task.result()))
    close = getattr(env, "close", None)
    if callable(close):
        runtime.add_close_handler(close)
    return RoboDojoRuntimeBundle(runtime, task, sensors, actions, render)


def _task_result(status: TaskStatus, aggregate: dict[str, Any]) -> dict[str, Any]:
    details = {
        str(index): {
            "done": status.done[index],
            "success": status.success[index],
            "score": status.scores[index],
            "reward": status.rewards[index],
            "action_count": status.action_count[index],
        }
        for index in range(len(status.done))
    }
    return {
        "success_rate": aggregate["success_rate"],
        "score": aggregate["mean_score"],
        "episode_count": aggregate["completed_envs"],
        "action_count": sum(status.action_count),
        "details": details,
    }
