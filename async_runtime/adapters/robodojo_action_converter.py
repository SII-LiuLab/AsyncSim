"""把 XPolicyLab 策略动作转换为 RoboDojo 可逐帧执行的控制块。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


class RoboDojoActionConverter:
    """调用异步 RoboDojo 环境的公开转换钩子并保留策略动作边界。"""

    def __init__(self, env: Any):
        converter = getattr(env, "convert_policy_action", None)
        if not callable(converter):
            raise TypeError("RoboDojo environment must provide convert_policy_action()")
        self.env = env
        self.convert_policy_action = converter

    def __call__(
        self,
        action: Mapping[str, Any],
        env_indices: tuple[int, ...],
    ) -> dict[int, list[list[dict[str, Any]]]]:
        env_actions = action.get("env_actions")
        if env_actions is None:
            if len(env_indices) != 1:
                raise ValueError("multi-env actions must use the 'env_actions' mapping")
            env_actions = {env_indices[0]: action}
        if not isinstance(env_actions, Mapping):
            raise TypeError("env_actions must be a mapping")

        converted: dict[int, list[list[dict[str, Any]]]] = {}
        for raw_env_idx, raw_actions in env_actions.items():
            env_idx = self._env_index(raw_env_idx)
            if env_idx not in env_indices:
                raise ValueError(f"action contains unmanaged environment index {env_idx}")
            policy_actions = self._policy_actions(raw_actions, env_idx)
            chunks = []
            for policy_action in policy_actions:
                control_sequence = self.convert_policy_action(policy_action, env_idx)
                if (
                    isinstance(control_sequence, (str, bytes, bytearray))
                    or not isinstance(control_sequence, Sequence)
                    or not control_sequence
                ):
                    raise ValueError(f"converted control sequence for env {env_idx} must be non-empty")
                chunk = []
                for target in control_sequence:
                    if not isinstance(target, Mapping) or not target:
                        raise TypeError(f"converted control target for env {env_idx} must be a non-empty mapping")
                    chunk.append(dict(target))
                chunks.append(chunk)
            converted[env_idx] = chunks
        return converted

    @staticmethod
    def _policy_actions(value: Any, env_idx: int) -> list[dict[str, Any]]:
        if isinstance(value, Mapping):
            return [dict(value)]
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)) and value:
            actions = []
            for action in value:
                if not isinstance(action, Mapping) or not action:
                    raise TypeError(f"each policy action for env {env_idx} must be a non-empty mapping")
                actions.append(dict(action))
            return actions
        raise ValueError(f"policy action sequence for env {env_idx} must be non-empty")

    @staticmethod
    def _env_index(value: Any) -> int:
        if isinstance(value, str):
            try:
                value = int(value)
            except ValueError as exc:
                raise ValueError(f"invalid environment index {value!r}") from exc
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"invalid environment index {value!r}")
        return value
