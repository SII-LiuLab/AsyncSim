from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "RoboDojo"))

from async_server.recording import RoboDojoVideoRecorder


class RoboDojoRecordingTests(unittest.TestCase):
    def test_diagnostic_recording_is_preserved_without_a_success_or_failure_label(self):
        class Writer:
            def __init__(self, path, *shape, fps):
                self.out_path = path
                Path(path).parent.mkdir(parents=True, exist_ok=True)

            def append(self, frame):
                Path(self.out_path).write_bytes(frame.tobytes())

            def close(self, **kwargs):
                pass

            def abort(self):
                Path(self.out_path).unlink(missing_ok=True)

        with tempfile.TemporaryDirectory() as directory:
            recorder = RoboDojoVideoRecorder(30, writer_factory=Writer)
            recorder.start(directory, cameras=["camera_0"])
            recorder.record({0: {"vision": {"camera_0": {"color": np.zeros((2, 2, 3), np.uint8)}}}})
            # The simulator closes before the host retrieves its finalized paths.
            recorder.close()
            paths = recorder.finish(None)
            self.assertEqual(len(paths), 1)
            self.assertTrue(paths[0].endswith("_diagnostic.mp4"))
            recorder.abort()
            self.assertTrue(Path(paths[0]).exists())
            self.assertEqual(recorder.finish(None), paths)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg required")
    def test_three_camera_mp4s_use_robodojo_writer(self) -> None:
        from utils.save_file import VideoStreamWriter

        with tempfile.TemporaryDirectory() as directory:
            recorder = RoboDojoVideoRecorder(25, writer_factory=VideoStreamWriter)
            recorder.start(directory)
            for value in (20, 80, 140):
                recorder.record({0: {"vision": {
                    name: {"color": np.full((16, 20, 3), value, dtype=np.uint8)}
                    for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")
                }}})
            paths = recorder.finish(True)
            self.assertEqual(paths, recorder.finish(True))
            self.assertEqual(len(paths), 3)
            for path in paths:
                self.assertTrue(path.endswith("_success.mp4"))
                probe = subprocess.run(
                    ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                     "stream=nb_frames,width,height,r_frame_rate", "-of", "json", path],
                    check=True, capture_output=True, text=True,
                )
                stream = json.loads(probe.stdout)["streams"][0]
                self.assertEqual(stream["nb_frames"], "3")
                self.assertEqual((stream["width"], stream["height"]), (20, 16))
                self.assertEqual(stream["r_frame_rate"], "25/1")
            self.assertFalse(list((Path(directory) / "_stream").glob("*.tmp.mp4")))

    def test_reset_aborts_unfinished_episode(self) -> None:
        class Writer:
            def __init__(self, path, *shape, fps):
                self.out_path = path
                self.aborted = False

            def append(self, frame):
                pass

            def abort(self):
                self.aborted = True

        with tempfile.TemporaryDirectory() as directory:
            recorder = RoboDojoVideoRecorder(25, writer_factory=Writer)
            recorder.start(directory)
            recorder.record({0: {"vision": {"cam_head": {"color": np.zeros((2, 2, 3), dtype=np.uint8)}}}})
            writer = recorder._writers["cam_head"]
            recorder.start(directory)
            self.assertTrue(writer.aborted)
            with self.assertRaisesRegex(RuntimeError, "cameras missing"):
                recorder.finish(False)
