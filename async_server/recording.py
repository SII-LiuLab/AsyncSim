"""RoboDojo video writer lifecycle for one AsyncSim benchmark episode."""

from __future__ import annotations

from collections.abc import Mapping
import os
from pathlib import Path
from typing import Any

import numpy as np


class RoboDojoVideoRecorder:
    """Write each rendered camera bundle once using RoboDojo's ffmpeg writer."""

    CAMERAS = frozenset({"cam_head", "cam_left_wrist", "cam_right_wrist"})

    def __init__(self, fps: float, *, writer_factory: Any = None, env_index: int = 0) -> None:
        self.fps = fps
        self.env_index = env_index
        self._writer_factory = writer_factory
        self._directory: Path | None = None
        self._writers: dict[str, Any] = {}
        self._finished_paths: list[str] = []
        self._cameras = self.CAMERAS

    def start(self, directory: str | None, *, cameras=None) -> None:
        self.abort()
        self._finished_paths = []
        self._cameras = self.CAMERAS if cameras is None else frozenset(cameras)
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
                if not camera.replace("_", "").isalnum():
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
            if set(writers) != self._cameras:
                raise RuntimeError(f"RoboDojo video cameras missing: {sorted(self._cameras - set(writers))}")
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
        self._finished_paths = paths
        return paths

    def abort(self) -> None:
        writers, self._writers = self._writers, {}
        self._directory = None
        for writer in writers.values():
            writer.abort()

    def close(self) -> None:
        """Preserve a normal diagnostic stop; reset still aborts its unfinished video."""
        if self._writers and set(self._writers) == self._cameras:
            self.finish(None)
        else:
            self.abort()
