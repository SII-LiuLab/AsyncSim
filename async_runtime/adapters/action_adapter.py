"""将异步动作转换为 RoboDojo 低层控制序列。"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from typing import Any

from async_runtime.packet import ActionPacket

ControlTarget = Mapping[str, Any]
ControlSequence = Sequence[ControlTarget]
ConvertedActions = Mapping[int, ControlSequence]
ActionConverter = Callable[[Mapping[str, Any], tuple[int, ...]], ConvertedActions]
MetaControlFactory = Callable[[Mapping[str, Any]], Any]
ActionCompleteHandler = Callable[[tuple[int, ...]], None]


class ActionAdapter:
    """维护可抢占控制序列，并在每个 physics tick 推进 RoboDojo。

    ``ActionPacket.action`` 在 P1 边界上已经是低层控制目标。单环境时可直接传
    控制字典；多环境时使用 ``env_actions``，其键为环境编号，值为一个控制
    字典或控制字典序列。策略输出到该格式的转换由后续 ManiMux 层负责。
    """

    def __init__(
        self,
        env: Any,
        *,
        env_idx_list: Sequence[int] | None = None,
        converter: ActionConverter | None = None,
        meta_control_factory: MetaControlFactory | None = None,
        on_action_complete: ActionCompleteHandler | None = None,
    ):
        self.env = env
        self.robot_manager = self._require_attr(env, "robot_manager")
        self.control_manager = self._require_attr(self.robot_manager, "control_manager")
        num_envs = self._positive_int(getattr(env, "num_envs", None), "env.num_envs")
        self.num_envs = num_envs
        if env_idx_list is None:
            env_idx_list = tuple(range(num_envs))
        self.env_idx_list = self._env_indices(env_idx_list, num_envs)
        self.converter = converter or self._default_converter
        if not callable(self.converter):
            raise TypeError("converter must be callable")
        self.meta_control_factory = meta_control_factory or self._load_meta_control_factory()
        if on_action_complete is not None and not callable(on_action_complete):
            raise TypeError("on_action_complete must be callable or None")
        self.on_action_complete = on_action_complete
        self._pending = {env_idx: deque() for env_idx in self.env_idx_list}
        self._pending_packet: dict[int, int] = {}
        self._held: dict[int, dict[str, Any]] = {}
        self._last_packet_seq: int | None = None

    def apply(self, packet: ActionPacket) -> None:
        """用新动作抢占目标环境中尚未执行的旧控制序列。"""
        converted = self.converter(packet.action, self.env_idx_list)
        if not isinstance(converted, Mapping) or not converted:
            raise ValueError("action converter must return a non-empty env mapping")
        unknown = set(converted).difference(self.env_idx_list)
        if unknown:
            raise ValueError(f"converted action contains unknown env indices: {sorted(unknown)}")

        normalized: dict[int, list[dict[str, Any]]] = {}
        for raw_env_idx, sequence in converted.items():
            env_idx = self._env_index(raw_env_idx)
            if env_idx not in self._pending:
                raise ValueError(f"env index {env_idx} is not managed by this adapter")
            normalized[env_idx] = self._control_sequence(sequence, env_idx)

        for env_idx, sequence in normalized.items():
            self._pending[env_idx].clear()
            self._pending[env_idx].extend(deepcopy(sequence))
            self._pending_packet[env_idx] = packet.seq
            if packet.hold:
                self._held[env_idx] = deepcopy(sequence[-1])
            else:
                self._held.pop(env_idx, None)
        self._last_packet_seq = packet.seq

    def hold(self, packet: ActionPacket) -> None:
        """hold 由 ``advance`` 重放最后目标，此回调只校验当前动作。"""
        if self._last_packet_seq is not None and packet.seq != self._last_packet_seq:
            raise RuntimeError("runtime attempted to hold a superseded action")

    def release(self) -> None:
        """动作不再有效时停止保持，但保留尚未到期的新动作序列。"""
        self._held.clear()

    def advance(self, sim_ts: float, dt: float) -> None:
        """应用一帧控制并推进一次物理；无动作时也持续推进。"""
        del sim_ts, dt
        meta_controls: list[Any] = [[] for _ in range(self.num_envs)]
        active = False
        completed: list[int] = []
        for env_idx in self.env_idx_list:
            if self._pending[env_idx]:
                target = self._pending[env_idx].popleft()
                if not self._pending[env_idx] and env_idx in self._pending_packet:
                    completed.append(env_idx)
                    self._pending_packet.pop(env_idx)
            else:
                target = self._held.get(env_idx)
            if target is None:
                continue
            meta_control = self.meta_control_factory(deepcopy(target))
            meta_control = self.control_manager.update_current_missing_ctrl_info(env_idx, meta_control)
            self.control_manager.update_prev_control(env_idx, meta_control)
            meta_controls[env_idx] = meta_control
            active = True

        if active:
            self.robot_manager.control_robot(meta_control_list=meta_controls)
        self.env.sim_step(render=False)
        if completed and self.on_action_complete is not None:
            self.on_action_complete(tuple(completed))

    def reset(self) -> None:
        for queue in self._pending.values():
            queue.clear()
        self._pending_packet.clear()
        self._held.clear()
        self._last_packet_seq = None

    def bind(self, runtime: Any) -> None:
        """将动作、物理推进和 reset 生命周期一次性绑定到 runtime。"""
        runtime.set_action_handlers(self.apply, self.hold, self.release)
        runtime.set_physics_handler(self.advance)
        runtime.add_reset_handler(self.reset)

    def pending_steps(self, env_idx: int) -> int:
        env_idx = self._env_index(env_idx)
        if env_idx not in self._pending:
            raise ValueError(f"env index {env_idx} is not managed by this adapter")
        return len(self._pending[env_idx])

    def _default_converter(self, action: Mapping[str, Any], env_indices: tuple[int, ...]) -> ConvertedActions:
        env_actions = action.get("env_actions")
        if env_actions is None:
            if len(env_indices) != 1:
                raise ValueError("multi-env actions must use the 'env_actions' mapping")
            return {env_indices[0]: [dict(action)]}
        if not isinstance(env_actions, Mapping):
            raise TypeError("env_actions must be a mapping")

        converted: dict[int, ControlSequence] = {}
        for raw_env_idx, raw_sequence in env_actions.items():
            env_idx = self._env_index(raw_env_idx)
            if isinstance(raw_sequence, Mapping):
                converted[env_idx] = [dict(raw_sequence)]
            elif isinstance(raw_sequence, Sequence) and not isinstance(raw_sequence, (str, bytes, bytearray)):
                converted[env_idx] = raw_sequence
            else:
                raise TypeError(f"action for env {env_idx} must be a mapping or sequence")
        return converted

    @staticmethod
    def _control_sequence(sequence: ControlSequence, env_idx: int) -> list[dict[str, Any]]:
        if isinstance(sequence, (str, bytes, bytearray)) or not isinstance(sequence, Sequence) or not sequence:
            raise ValueError(f"control sequence for env {env_idx} must be non-empty")
        result = []
        for target in sequence:
            if not isinstance(target, Mapping) or not target:
                raise TypeError(f"each control target for env {env_idx} must be a non-empty mapping")
            result.append(dict(target))
        return result

    @staticmethod
    def _load_meta_control_factory() -> MetaControlFactory:
        try:
            from env.robot_manager.control_manager import MetaControl
        except ImportError as exc:
            raise RuntimeError(
                "RoboDojo is not importable; pass meta_control_factory when constructing ActionAdapter"
            ) from exc
        return MetaControl

    @staticmethod
    def _require_attr(value: Any, name: str) -> Any:
        result = getattr(value, name, None)
        if result is None:
            raise TypeError(f"object must provide {name}")
        return result

    @staticmethod
    def _positive_int(value: Any, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
        return value

    @classmethod
    def _env_indices(cls, values: Sequence[int], num_envs: int) -> tuple[int, ...]:
        indices = tuple(cls._env_index(value) for value in values)
        if not indices or len(set(indices)) != len(indices):
            raise ValueError("env_idx_list must be non-empty and contain no duplicates")
        if any(index >= num_envs for index in indices):
            raise ValueError("env_idx_list contains an out-of-range index")
        return indices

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
