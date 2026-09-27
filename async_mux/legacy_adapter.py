"""将 ManiMux snapshot 转换为现有 XPolicyLab 观测和动作调用。"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import time
from typing import Any, Protocol

from async_mux.interface import AsyncMuxInterface
from async_mux.observation_mux import ObservationSnapshot


class LegacyModelClient(Protocol):
    def call(self, func_name: str | None = None, obs: Any = None, **kwargs: Any) -> Any: ...


@dataclass(frozen=True, slots=True)
class LegacyObservationBatch:
    snapshot: ObservationSnapshot
    observations: Mapping[int, Mapping[str, Any]]

    def observation(self, env_idx: int = 0) -> dict[str, Any]:
        try:
            return deepcopy(dict(self.observations[env_idx]))
        except KeyError as exc:
            raise KeyError(f"snapshot does not contain env {env_idx}") from exc

    def as_list(self, env_indices: Sequence[int] | None = None) -> list[dict[str, Any]]:
        indices = sorted(self.observations) if env_indices is None else list(env_indices)
        return [self.observation(index) for index in indices]

    def timing_metadata(self) -> dict[str, Any]:
        return self.snapshot.audit.to_dict()


class LegacyObservationAdapter:
    """恢复 RoboDojo ``vision/state/instruction`` 观测结构。"""

    _CAMERA_FIELDS = {"rgb": "color", "depth": "depth", "approximate_depth": "approximate_depth"}

    def convert(self, snapshot: ObservationSnapshot) -> LegacyObservationBatch:
        observations: dict[int, dict[str, Any]] = {}
        for stream, frame in snapshot.frames.items():
            if frame.payload is None:
                continue
            payload = self._per_env(frame.payload, stream)
            for env_idx, value in payload.items():
                observation = observations.setdefault(env_idx, {"vision": {}, "state": {}, "action": {}})
                self._merge(observation, stream, value)
        return LegacyObservationBatch(snapshot, observations)

    def _merge(self, observation: dict[str, Any], stream: str, value: Any) -> None:
        if stream == "proprio" or stream.startswith("proprio."):
            if not isinstance(value, Mapping):
                raise TypeError(f"stream {stream!r} payload must contain a state mapping per environment")
            observation["state"].update(deepcopy(dict(value)))
            return
        if stream == "language.instruction":
            observation["instruction"] = deepcopy(value)
            return
        if stream.startswith("camera."):
            body = stream[len("camera.") :]
            camera_name, separator, modality = body.rpartition(".")
            field = self._CAMERA_FIELDS.get(modality)
            if not separator or not camera_name or field is None:
                raise KeyError(f"unsupported legacy camera stream {stream!r}")
            observation["vision"].setdefault(camera_name, {})[field] = deepcopy(value)
            return
        observation.setdefault("streams", {})[stream] = deepcopy(value)

    @staticmethod
    def _per_env(payload: Any, stream: str) -> dict[int, Any]:
        if not isinstance(payload, Mapping):
            raise TypeError(f"stream {stream!r} payload must be keyed by environment index")
        result = {}
        for raw_index, value in payload.items():
            if isinstance(raw_index, bool):
                raise ValueError(f"stream {stream!r} has invalid environment index {raw_index!r}")
            try:
                env_idx = int(raw_index)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"stream {stream!r} has invalid environment index {raw_index!r}") from exc
            if env_idx < 0:
                raise ValueError(f"stream {stream!r} has invalid environment index {raw_index!r}")
            if env_idx in result:
                raise ValueError(f"stream {stream!r} repeats environment index {env_idx}")
            result[env_idx] = value
        return result


@dataclass(frozen=True, slots=True)
class LegacyInferenceResult:
    snapshot: ObservationSnapshot
    observations: LegacyObservationBatch
    actions: Any
    action_ack: Mapping[str, Any]
    policy_inference_time_s: float


class LegacyPolicyAdapter:
    """让现有同步 XPolicyLab model client 通过 ManiMux 运行。"""

    def __init__(
        self,
        mux: AsyncMuxInterface,
        model_client: LegacyModelClient,
        *,
        observation_adapter: LegacyObservationAdapter | None = None,
        env_indices: Sequence[int] = (0,),
        batch: bool = False,
    ):
        indices = tuple(env_indices)
        invalid = any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in indices)
        if not indices or len(set(indices)) != len(indices) or invalid:
            raise ValueError("env_indices must be unique non-negative integers")
        self.mux = mux
        self.model_client = model_client
        self.observation_adapter = observation_adapter or LegacyObservationAdapter()
        self.env_indices = indices
        self.batch = batch

    async def reset(self, *, seed: int | None = None, episode_id: str | None = None) -> dict[str, Any]:
        info = await self.mux.reset(seed=seed, episode_id=episode_id)
        await asyncio.to_thread(self.model_client.call, func_name="reset")
        return info

    async def infer_and_submit(
        self,
        *,
        sim_ts: float | None = None,
        apply_after: float | None = None,
        expires_at: float | None = None,
        hold: bool = True,
    ) -> LegacyInferenceResult:
        snapshot = await self.mux.snapshot(sim_ts=sim_ts)
        observations = self.observation_adapter.convert(snapshot)
        inference_started = time.perf_counter()
        if self.batch:
            observation_list = observations.as_list(self.env_indices)
            await asyncio.to_thread(self.model_client.call, func_name="update_obs_batch", obs=observation_list)
            actions = await asyncio.to_thread(
                self.model_client.call,
                func_name="get_action_batch",
                obs=list(self.env_indices),
            )
        else:
            observation = observations.observation(self.env_indices[0])
            await asyncio.to_thread(self.model_client.call, func_name="update_obs", obs=observation)
            actions = await asyncio.to_thread(self.model_client.call, func_name="get_action")
        policy_inference_time_s = time.perf_counter() - inference_started
        action_payload = self._action_payload(actions)
        ack = await self.mux.submit_action(
            action_payload,
            issued_ts=snapshot.sim_ts,
            apply_after=apply_after,
            expires_at=expires_at,
            hold=hold,
        )
        return LegacyInferenceResult(snapshot, observations, actions, ack, policy_inference_time_s)

    def _action_payload(self, actions: Any) -> dict[str, Any]:
        if self.batch:
            if not isinstance(actions, Sequence) or isinstance(actions, (str, bytes, bytearray)):
                raise TypeError("get_action_batch must return one action sequence per environment")
            if len(actions) != len(self.env_indices):
                raise ValueError("get_action_batch returned an unexpected number of environments")
            return {
                "env_actions": {
                    env_idx: self._action_sequence(env_actions)
                    for env_idx, env_actions in zip(self.env_indices, actions)
                }
            }
        return {"env_actions": {self.env_indices[0]: self._action_sequence(actions)}}

    @staticmethod
    def _action_sequence(actions: Any) -> list[dict[str, Any]]:
        if isinstance(actions, Mapping):
            return [dict(actions)]
        if isinstance(actions, Sequence) and not isinstance(actions, (str, bytes, bytearray)):
            sequence = []
            for action in actions:
                if not isinstance(action, Mapping):
                    raise TypeError("each legacy action must be a mapping")
                sequence.append(dict(action))
            if sequence:
                return sequence
        raise ValueError("legacy policy must return a non-empty action sequence")
