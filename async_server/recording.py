"""RoboDojo video writer lifecycle for one AsyncSim benchmark episode."""

from __future__ import annotations

from collections.abc import Collection, Mapping
import os
from pathlib import Path
from typing import Any

import numpy as np


class RoboDojoVideoRecorder:
    """Write each rendered camera bundle once using RoboDojo's ffmpeg writer."""

    CAMERAS = frozenset({"cam_head", "cam_left_wrist", "cam_right_wrist"})

    def __init__(
        self,
        fps: float,
        *,
        writer_factory: Any = None,
        expected_cameras: Collection[str] | None = None,
        env_index: int = 0,
    ) -> None:
        if isinstance(env_index, bool) or not isinstance(env_index, int) or env_index < 0:
            raise ValueError("env_index must be a non-negative integer")
        if expected_cameras is not None:
            cameras = frozenset(expected_cameras)
            if not cameras or any(not isinstance(name, str) or not name.strip() for name in cameras):
                raise ValueError("expected_cameras must contain non-empty camera names")
            self.expected_cameras = cameras
        else:
            self.expected_cameras = self.CAMERAS
        self.fps = fps
        self.env_index = env_index
        self._writer_factory = writer_factory
        self._directory: Path | None = None
        self._writers: dict[str, Any] = {}
        self._finished_paths: list[str] = []
        # ``_cameras`` remains the per-run override used by the existing runtime API.
        self._cameras = self.expected_cameras

    def start(self, directory: str | None, *, cameras=None) -> None:
        self.abort()
        self._finished_paths = []
        self._cameras = self.expected_cameras if cameras is None else frozenset(cameras)
        if directory is not None:
            if self.fps <= 0:
                raise ValueError("RoboDojo video recording requires a positive collect_freq")
            self._directory = Path(directory)

    def record(self, observations: Mapping[int, Mapping[str, Any]]) -> None:
        if self._directory is None:
            return
        if self._writer_factory is None:
            from utils.save_file import VideoStreamWriter

            self._writer_factory = VideoStreamWriter
        for camera, data in observations[self.env_index].get("vision", {}).items():
            color = data.get("color")
            if color is None:
                continue
            frame = np.ascontiguousarray(color)
            if frame.ndim != 3 or frame.shape[2] not in (3, 4):
                raise ValueError(f"invalid RoboDojo RGB frame for {camera}")
            if camera not in self._writers:
                # Keep the historical custom-camera API while rejecting path-like names.
                if not isinstance(camera, str) or not camera.replace("_", "").isalnum():
                    raise ValueError(f"invalid RoboDojo camera name {camera!r}")
                path = self._directory / "_stream" / f"episode_0000000_{camera}.tmp.mp4"
                if path.exists():
                    raise FileExistsError(path)
                self._writers[camera] = self._writer_factory(
                    str(path), *frame.shape, fps=self.fps,
                )
            self._writers[camera].append(frame)

    def finish(self, success: bool | None) -> list[str]:
        if self._directory is None:
            return list(self._finished_paths)
        directory = self._directory
        writers, self._writers = self._writers, {}
        self._directory = None
        paths = []
        try:
            expected_cameras = self._cameras
            if set(writers) != expected_cameras:
                missing = sorted(expected_cameras - set(writers))
                if missing:
                    raise RuntimeError(f"RoboDojo video cameras missing: {missing}")
                extra = sorted(set(writers) - expected_cameras)
                raise RuntimeError(f"RoboDojo video cameras unexpected: {extra}")
            for camera, writer in sorted(writers.items()):
                outcome = "diagnostic" if success is None else "success" if success else "fail"
                target = directory / f"episode_0000000_{camera}_{outcome}.mp4"
                if target.exists():
                    raise FileExistsError(target)
                writer.close(announce=False)
                os.replace(writer.out_path, target)
                paths.append(str(target))
        except BaseException:
            for writer in writers.values():
                writer.abort()
            raise
        finally:
            self._cleanup_stream_dir(directory)
        self._finished_paths = paths
        return paths

    def abort(self) -> None:
        directory = self._directory
        writers, self._writers = self._writers, {}
        self._directory = None
        try:
            for writer in writers.values():
                writer.abort()
        finally:
            self._cleanup_stream_dir(directory)

    @staticmethod
    def _cleanup_stream_dir(directory: Path | None) -> None:
        """在临时视频清理后删除空的 ``_stream`` 目录，避免阻塞失败 run 重试。"""
        if directory is None:
            return
        stream_dir = directory / "_stream"
        if stream_dir.is_dir():
            try:
                stream_dir.rmdir()
            except OSError:
                pass

    def close(self) -> None:
        """Preserve a normal diagnostic stop; reset still aborts its unfinished video."""
        if self._writers and set(self._writers) == self._cameras:
            self.finish(None)
        else:
            self.abort()
