"""RoboDojo task reset、reward、done 和结果适配器。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class TaskStatus:
    rewards: tuple[float, ...]
    scores: tuple[float, ...]
    done: tuple[bool, ...]
    success: tuple[bool, ...]
    action_count: tuple[int, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TaskAdapter:
    """始终通过 RoboDojo 真实状态计算 episode 结果。"""

    def __init__(self, env: Any, *, step_limit: int | None = None, scoped_rewards: Any = None):
        self.env = env
        self.reward_manager = getattr(env, "reward_manager", None)
        if self.reward_manager is None:
            raise TypeError("env must provide reward_manager")
        self.num_envs = self._positive_int(getattr(env, "num_envs", None), "env.num_envs")
        if step_limit is None:
            step_limit = getattr(env, "step_lim", None)
        self.step_limit = self._positive_int(step_limit, "step_limit")
        self._action_count = [0] * self.num_envs
        self._done = [False] * self.num_envs
        self._success = [False] * self.num_envs
        self._last_rewards = [0.0] * self.num_envs
        self._last_scores = [0.0] * self.num_envs
        self.scoped_rewards = scoped_rewards

    def reset(self, seed: Any = None, options: dict[str, Any] | None = None) -> TaskStatus:
        """重置任务并重新注册当前任务的 reward/score 条件。"""
        kwargs: dict[str, Any] = {}
        if seed is not None:
            kwargs["seed"] = seed
        if options is not None:
            kwargs["options"] = options
        self.env.reset(**kwargs)
        self._action_count = [0] * self.num_envs
        self._done = [False] * self.num_envs
        self._success = [False] * self.num_envs
        self._last_rewards = [0.0] * self.num_envs
        self._last_scores = [0.0] * self.num_envs

        init_state = getattr(self.reward_manager, "init_state", None)
        if callable(init_state):
            init_state()
        run_reward = getattr(self.env, "run_reward", None)
        if callable(run_reward):
            run_reward()
        configure_score = getattr(self.env, "get_score", None)
        if callable(configure_score):
            configure_score()
        return self.status()

    def control_step_complete(self, env_idx_list: list[int] | tuple[int, ...] | None = None) -> TaskStatus:
        """固定仿真控制周期完成后计步并判定；保持目标也消耗评测时间。"""
        if env_idx_list is None:
            env_idx_list = tuple(index for index in range(self.num_envs) if not self._done[index])
        indices = self._env_indices(env_idx_list)
        active = [index for index in indices if not self._done[index]]
        if active:
            env_action_count = getattr(self.env, "take_action_cnt", None)
            if isinstance(env_action_count, list) and len(env_action_count) == self.num_envs:
                for index in active:
                    env_action_count[index] += 1
            self.reward_manager.step(env_idx_list=active)
            for index in active:
                self._action_count[index] += 1
            if getattr(self.env, "interact", False):
                for hook_name in ("query_support_arm_traj", "check_support_arm_stable"):
                    hook = getattr(self.env, hook_name, None)
                    if callable(hook):
                        for index in active:
                            hook(env_idx=index)
        final_check = any(self._action_count[index] >= self.step_limit for index in active)
        if self.scoped_rewards is not None:
            for index in active:
                self.evaluate(final_check=self._action_count[index] >= self.step_limit, env_idx_list=[index])
            return self.status()
        return self.evaluate(final_check=final_check, env_idx_list=active)

    def evaluate(self, *, final_check: bool = False, env_idx_list=None) -> TaskStatus:
        indices = self._env_indices(tuple(range(self.num_envs)) if env_idx_list is None else env_idx_list)
        active = tuple(i for i in indices if not self._done[i])
        if not active:
            return self.status()
        if self.scoped_rewards is not None:
            rewards, scores = self.scoped_rewards.evaluate(active, final_check=final_check)
            rewards = list(rewards)
        else:
            rewards = list(self.reward_manager.get_reward(final_check=final_check))
        if len(rewards) != self.num_envs:
            raise ValueError("reward manager returned an unexpected number of rewards")
        get_score = getattr(self.reward_manager, "get_score", None)
        if self.scoped_rewards is not None:
            scores = list(scores)
        elif callable(get_score):
            try:
                scores = list(get_score(reward_lst=rewards))
            except TypeError:
                scores = list(get_score())
        else:
            scores = [0.0] * self.num_envs
        if len(scores) != self.num_envs:
            raise ValueError("reward manager returned an unexpected number of scores")

        for i in active:
            self._last_rewards[i] = float(rewards[i])
            self._last_scores[i] = float(scores[i])
        env_success = getattr(self.env, "success", None)
        env_end = getattr(self.env, "end_flag", None)
        for index in active:
            reward = self._last_rewards[index]
            if self._done[index]:
                continue
            if reward > 1.0 - 1e-3:
                self._done[index] = True
                self._success[index] = True
            elif (
                isinstance(env_success, list)
                and len(env_success) == self.num_envs
                and not bool(env_success[index])
            ) or self._action_count[index] >= self.step_limit:
                self._done[index] = True
                self._success[index] = False
            if self._done[index]:
                if isinstance(env_success, list) and len(env_success) == self.num_envs:
                    env_success[index] = self._success[index]
                if isinstance(env_end, list) and len(env_end) == self.num_envs:
                    env_end[index] = True
        return self.status()

    def status(self) -> TaskStatus:
        return TaskStatus(
            rewards=tuple(self._last_rewards),
            scores=tuple(self._last_scores),
            done=tuple(self._done),
            success=tuple(self._success),
            action_count=tuple(self._action_count),
        )

    def result(self) -> dict[str, Any]:
        completed = sum(self._done)
        success_count = sum(self._success)
        return {
            "status": self.status().to_dict(),
            "completed_envs": completed,
            "success_rate": success_count / completed if completed else 0.0,
            "mean_score": sum(self._last_scores) / self.num_envs,
        }

    def _env_indices(self, values: list[int] | tuple[int, ...]) -> tuple[int, ...]:
        indices = tuple(values)
        if len(set(indices)) != len(indices):
            raise ValueError("env_idx_list must not contain duplicates")
        for index in indices:
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < self.num_envs:
                raise ValueError(f"invalid environment index {index!r}")
        return indices

    @staticmethod
    def _positive_int(value: Any, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
        return value
