"""RoboDojo 相机渲染同步适配器。"""

from __future__ import annotations

import math
from typing import Any


class RenderAdapter:
    """在视觉采样前执行 RoboDojo 的 render fence。

    同一个仿真时间可能有多条相机流到期。适配器只执行一次 fence，随后各流
    可以读取同一批已对齐的相机缓冲区。
    """

    def __init__(self, obs_manager: Any):
        render_for_capture = getattr(obs_manager, "render_for_capture", None)
        if not callable(render_for_capture):
            raise TypeError("obs_manager must provide render_for_capture()")
        self._render_for_capture = render_for_capture
        self._last_capture_ts: float | None = None
        self._render_count = 0

    def capture(self, capture_ts: float, *, force: bool = False) -> bool:
        """确保 ``capture_ts`` 对应的相机帧可读，返回是否执行了 fence。"""
        capture_ts = self._timestamp(capture_ts)
        if self._last_capture_ts is not None:
            if capture_ts < self._last_capture_ts - 1e-12:
                raise ValueError("camera capture timestamps must be non-decreasing")
            if not force and math.isclose(capture_ts, self._last_capture_ts, rel_tol=0.0, abs_tol=1e-12):
                return False
        self._render_for_capture()
        self._last_capture_ts = capture_ts
        self._render_count += 1
        return True

    def reset(self) -> None:
        self._last_capture_ts = None
        self._render_count = 0

    @property
    def render_count(self) -> int:
        return self._render_count

    @staticmethod
    def _timestamp(value: float) -> float:
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("capture_ts must be a finite non-negative value")
        return value
