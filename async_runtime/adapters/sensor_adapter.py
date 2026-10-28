"""将 RoboDojo 原始观测拆成稳定命名的异步数据流。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
import math
from typing import Any

from async_runtime.adapters.render_adapter import RenderAdapter

StreamExtractor = Callable[[Mapping[int, Mapping[str, Any]]], Any]


class SensorAdapter:
    """从 ``ObsManager`` 读取批量观测并按 stream 名提取 payload。"""

    _VISION_SUFFIXES = {"rgb": "color", "depth": "depth", "approximate_depth": "approximate_depth"}

    def __init__(
        self,
        obs_manager: Any,
        *,
        env_idx_list: Sequence[int] | None = None,
        render_adapter: RenderAdapter | None = None,
        stream_extractors: Mapping[str, StreamExtractor] | None = None,
        on_vision_snapshot: Callable[[Mapping[int, Mapping[str, Any]]], None] | None = None,
        version_provider=None,
        observation_reader=None,
        copy_payload: bool = False,
    ):
        get_obs = getattr(obs_manager, "get_obs", None)
        if not callable(get_obs):
            raise TypeError("obs_manager must provide get_obs()")
        self.obs_manager = obs_manager
        self.env_idx_list = None if env_idx_list is None else self._env_indices(env_idx_list)
        self.render_adapter = render_adapter
        self.stream_extractors = dict(stream_extractors or {})
        self.on_vision_snapshot = on_vision_snapshot
        if any(not callable(extractor) for extractor in self.stream_extractors.values()):
            raise TypeError("all stream extractors must be callable")
        self._cache_ts: float | None = None
        self._cache_vision_ready = False
        self._cache: Mapping[int, Mapping[str, Any]] | None = None
        self._version_provider = version_provider
        self._observation_reader = observation_reader
        self._copy_payload = copy_payload
        self._cache_version = None

    def capture(self, stream: str, capture_ts: float) -> Any:
        """返回一条流在 ``capture_ts`` 的原始 payload。"""
        if not isinstance(stream, str) or not stream.strip():
            raise ValueError("stream must be a non-empty string")
        capture_ts = self._timestamp(capture_ts)
        needs_vision = stream.startswith("camera.")
        observations = self._snapshot(capture_ts, needs_vision=needs_vision)
        extractor = self.stream_extractors.get(stream)
        if extractor is not None:
            return extractor(observations)
        return self._extract_builtin(stream, observations)

    def reset(self) -> None:
        self._cache_ts = None
        self._cache_vision_ready = False
        self._cache = None
        self._cache_version = None
        if self.render_adapter is not None:
            self.render_adapter.reset()

    def _snapshot(self, capture_ts: float, *, needs_vision: bool) -> Mapping[int, Mapping[str, Any]]:
        same_tick = self._cache_ts is not None and math.isclose(capture_ts, self._cache_ts, rel_tol=0.0, abs_tol=1e-12)
        version = None if self._version_provider is None else self._version_provider()
        same_tick = same_tick and self._cache_version == version
        must_refresh = self._cache is None or not same_tick or (needs_vision and not self._cache_vision_ready)
        if must_refresh:
            if needs_vision:
                if self.render_adapter is None:
                    raise RuntimeError("camera streams require a RenderAdapter")
                self.render_adapter.capture(capture_ts)
            observations = (self.obs_manager.get_obs(env_idx_list=self.env_idx_list)
                            if self._observation_reader is None
                            else self._observation_reader(self.env_idx_list, needs_vision))
            if not isinstance(observations, Mapping):
                raise TypeError("ObsManager.get_obs() must return a mapping")
            if needs_vision and self.on_vision_snapshot is not None:
                self.on_vision_snapshot(observations)
            self._cache = deepcopy(observations) if self._copy_payload else observations
            self._cache_ts = capture_ts
            self._cache_version = version
            self._cache_vision_ready = needs_vision
        return self._cache

    def _extract_builtin(self, stream: str, observations: Mapping[int, Mapping[str, Any]]) -> Any:
        if stream == "proprio":
            return self._per_env(observations, lambda obs: dict(obs.get("state", {})))
        if stream == "proprio.joint_state":
            return self._per_env(
                observations,
                lambda obs: {key: value for key, value in obs.get("state", {}).items() if key.endswith("joint_state")},
            )
        if stream == "proprio.ee_pose":
            return self._per_env(
                observations,
                lambda obs: {key: value for key, value in obs.get("state", {}).items() if key.endswith("ee_pose")},
            )
        if stream == "language.instruction":
            return self._per_env(observations, lambda obs: obs.get("instruction"))
        if stream.startswith("camera."):
            return self._extract_camera(stream, observations)
        raise KeyError(f"unsupported stream {stream!r}")

    def _extract_camera(self, stream: str, observations: Mapping[int, Mapping[str, Any]]) -> dict[int, Any]:
        body = stream[len("camera.") :]
        camera_name, separator, modality = body.rpartition(".")
        field = self._VISION_SUFFIXES.get(modality)
        if not separator or not camera_name or field is None:
            raise KeyError(f"unsupported camera stream {stream!r}")

        payload: dict[int, Any] = {}
        for env_idx, observation in observations.items():
            vision = observation.get("vision", {})
            if camera_name not in vision:
                raise KeyError(f"camera {camera_name!r} is absent for env {env_idx}")
            camera = vision[camera_name]
            if field not in camera:
                raise KeyError(f"modality {field!r} is absent from camera {camera_name!r} for env {env_idx}")
            payload[int(env_idx)] = camera[field]
        return payload

    @staticmethod
    def _per_env(
        observations: Mapping[int, Mapping[str, Any]], extractor: Callable[[Mapping[str, Any]], Any]
    ) -> dict[int, Any]:
        return {int(env_idx): extractor(observation) for env_idx, observation in observations.items()}

    @staticmethod
    def _env_indices(values: Sequence[int]) -> tuple[int, ...]:
        indices = tuple(values)
        if not indices or any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in indices):
            raise ValueError("env_idx_list must contain non-negative integers")
        if len(set(indices)) != len(indices):
            raise ValueError("env_idx_list must not contain duplicates")
        return indices

    @staticmethod
    def _timestamp(value: float) -> float:
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("capture_ts must be a finite non-negative value")
        return value
