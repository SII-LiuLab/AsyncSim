"""RoboDojo 相机渲染同步适配器。"""

from __future__ import annotations

import math
from typing import Any


class RenderAdapter:
    """在视觉采样前执行 RoboDojo 的 render fence。

    同一个仿真时间可能有多条相机流到期。适配器只执行一次 fence，随后各流
    可以读取同一批已对齐的相机缓冲区。
    """

    def __init__(self, obs_manager: Any, *, version_provider=None):
        render_for_capture = getattr(obs_manager, "render_for_capture", None)
        if not callable(render_for_capture):
            raise TypeError("obs_manager must provide render_for_capture()")
        self._render_for_capture = render_for_capture
        self._last_capture_ts: float | None = None
        self._render_count = 0
        self._version_provider = version_provider
        self._last_version = None

    def capture(self, capture_ts: float) -> bool:
        """确保 ``capture_ts`` 对应的相机帧可读，返回是否执行了 fence。"""
        capture_ts = self._timestamp(capture_ts)
        version = None if self._version_provider is None else self._version_provider()
        if self._last_capture_ts is not None:
            if capture_ts < self._last_capture_ts - 1e-12:
                raise ValueError("camera capture timestamps must be non-decreasing")
            if (math.isclose(capture_ts, self._last_capture_ts, rel_tol=0.0, abs_tol=1e-12)
                    and version == self._last_version):
                return False
        self._render_for_capture()
        self._last_capture_ts = capture_ts
        self._last_version = None if self._version_provider is None else self._version_provider()
        self._render_count += 1
        return True

    def reset(self) -> None:
        self._last_capture_ts = None
        self._render_count = 0
        self._last_version = None

    @property
    def render_count(self) -> int:
        return self._render_count

    @staticmethod
    def _timestamp(value: float) -> float:
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("capture_ts must be a finite non-negative value")
        return value


class SceneRenderCoordinator:
    """Zero-dt rendering only. An epoch is not an environment's simulation time."""

    def __init__(self, render_pass=None, *, passes=3):
        if passes < 1:
            raise ValueError("render passes must be positive")
        if render_pass is None:
            import omni.replicator.core as rep
            render_pass = lambda: rep.orchestrator.step(delta_time=0.0, pause_timeline=True, wait_for_render=True)
        self._render_pass, self.passes = render_pass, passes
        self.epoch = 0

    def render(self):
        for _ in range(self.passes):
            self._render_pass()
        self.epoch += 1
