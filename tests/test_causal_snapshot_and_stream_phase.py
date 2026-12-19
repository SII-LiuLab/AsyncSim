from __future__ import annotations

import asyncio
import importlib
import sys
import types
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np

from async_runtime.clock import DeterministicClock
from async_runtime.episode import AsyncEpisodeRuntime
from async_runtime.latency import LatencyModel
from async_runtime.scheduler import StreamScheduler
from async_server.protocol import Request
from async_server.runtime import SimulatorLoop
from async_server.server import AsyncSimServer


class StreamSchedulerPhaseAndBootstrapTests(unittest.TestCase):
    def test_reset_preserves_per_stream_phase_offsets(self) -> None:
        scheduler = StreamScheduler()
        scheduler.register("proprio", rate_hz=100.0, start_ts=0.0)
        scheduler.register("camera.front.rgb", rate_hz=30.0, start_ts=0.012)
        scheduler.register("camera.wrist_left.rgb", rate_hz=30.0, start_ts=0.023)

        scheduler.tick(0.05)
        scheduler.reset(0.0)

        t0_events = scheduler.tick(0.0)
        self.assertEqual([event.stream for event in t0_events], ["proprio"])

        t12_events = scheduler.tick(0.012)
        self.assertIn("camera.front.rgb", [event.stream for event in t12_events])
        self.assertNotIn("camera.wrist_left.rgb", [event.stream for event in t12_events])

        t23_events = scheduler.tick(0.023)
        self.assertIn("camera.wrist_left.rgb", [event.stream for event in t23_events])

    def test_bootstrap_at_reset_and_stamp_sim_ts(self) -> None:
        scheduler = StreamScheduler(stamp_sim_ts=True, bootstrap_at_reset=True)
        scheduler.register("proprio", rate_hz=100.0, start_ts=0.0)
        scheduler.register("camera.front.rgb", rate_hz=25.0, start_ts=0.015)

        scheduler.reset(0.0)
        t0_events = scheduler.tick(0.0)
        self.assertEqual(
            [(event.stream, event.capture_ts) for event in t0_events],
            [("camera.front.rgb", 0.0), ("proprio", 0.0)],
        )

        # Positive-phase stream does not re-emit before its scheduled phase deadline 0.015s.
        t01_events = scheduler.tick(0.010)
        self.assertEqual([event.stream for event in t01_events], ["proprio"])
        self.assertAlmostEqual(t01_events[0].capture_ts, 0.010)

        # Once sim_ts crosses 0.015s (e.g. physical tick at 0.016s), stamp_sim_ts stamps reached tick 0.016s.
        t016_events = scheduler.tick(0.016)
        camera_events = [event for event in t016_events if event.stream == "camera.front.rgb"]
        self.assertEqual(len(camera_events), 1)
        self.assertAlmostEqual(camera_events[0].capture_ts, 0.016)


class CausalSnapshotAndBufferIsolationTests(unittest.TestCase):
    def test_read_snapshot_anchor_stream_clamps_future_camera_packets(self) -> None:
        runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.005)
        # Proprio has 20ms transport latency while camera has 0ms latency, so at sim_ts=0.04s
        # the latest visible proprio was captured at 0.02s while camera already has a packet at 0.04s.
        runtime.register_stream(
            "proprio",
            rate_hz=100.0,
            producer=lambda _s, ts: {"ts": ts},
            capacity=16,
            latency=LatencyModel(latency_s=0.020),
        )
        runtime.register_stream(
            "camera.front.rgb",
            rate_hz=50.0,
            producer=lambda _s, ts: {"frame_ts": ts},
            capacity=16,
            latency=LatencyModel(latency_s=0.0),
        )
        runtime.reset(episode_id="ep-causal")
        for _ in range(8):
            runtime.tick()  # advances to sim_ts = 0.040s

        unanchored = runtime.read_snapshot(("proprio", "camera.front.rgb"))
        proprio_ts = unanchored["packets"]["proprio"]["packet"]["capture_ts"]
        unanchored_cam_ts = unanchored["packets"]["camera.front.rgb"]["packet"]["capture_ts"]
        self.assertAlmostEqual(proprio_ts, 0.020, places=6)
        self.assertGreater(unanchored_cam_ts, proprio_ts)

        causal = runtime.read_snapshot(
            ("proprio", "camera.front.rgb"),
            anchor_stream="proprio",
        )
        causal_proprio_ts = causal["packets"]["proprio"]["packet"]["capture_ts"]
        causal_cam_ts = causal["packets"]["camera.front.rgb"]["packet"]["capture_ts"]
        self.assertAlmostEqual(causal_proprio_ts, 0.020, places=6)
        self.assertLessEqual(causal_cam_ts, causal_proprio_ts + 1e-12)
        self.assertAlmostEqual(causal_cam_ts, 0.020, places=6)

    def test_server_read_snapshot_validates_and_forwards_anchor_stream(self) -> None:
        runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.01)
        runtime.register_stream(
            "proprio",
            rate_hz=100.0,
            producer=lambda _s, ts: {"ts": ts},
            capacity=16,
            latency=LatencyModel(latency_s=0.02),
        )
        runtime.register_stream(
            "camera.front.rgb",
            rate_hz=100.0,
            producer=lambda _s, ts: {"ts": ts},
            capacity=16,
        )
        simulator = SimulatorLoop(runtime, tick_interval_s=0.25)
        simulator.start()
        server = AsyncSimServer(simulator)
        session = server.open_session()
        try:
            reset_resp = server.handle(session.session_id, Request("r1", "reset", {"seed": 1}))
            self.assertTrue(reset_resp.ok)
            for _ in range(4):
                runtime.tick()

            # Subscribing only to camera.front.rgb without subscribing to anchor_stream is rejected.
            sub_cam = server.handle(
                session.session_id,
                Request("r2", "subscribe", {"streams": ["camera.front.rgb"]}),
            )
            self.assertTrue(sub_cam.ok)
            unsub_anchor = server.handle(
                session.session_id,
                Request(
                    "r3",
                    "read_snapshot",
                    {"streams": ["camera.front.rgb"], "anchor_stream": "proprio"},
                ),
            )
            self.assertFalse(unsub_anchor.ok)
            self.assertEqual(unsub_anchor.error["code"], "invalid_request")

            # Once subscribed to proprio as well, anchor_stream clamps camera.front.rgb causally.
            sub_all = server.handle(
                session.session_id,
                Request("r4", "subscribe", {"streams": ["proprio", "camera.front.rgb"]}),
            )
            self.assertTrue(sub_all.ok)
            snap_resp = server.handle(
                session.session_id,
                Request(
                    "r5",
                    "read_snapshot",
                    {
                        "streams": ["proprio", "camera.front.rgb"],
                        "anchor_stream": "proprio",
                    },
                ),
            )
            self.assertTrue(snap_resp.ok)
            packets = snap_resp.payload["packets"]
            self.assertLessEqual(
                packets["camera.front.rgb"]["packet"]["capture_ts"],
                packets["proprio"]["packet"]["capture_ts"] + 1e-12,
            )
        finally:
            server.disconnect(session.session_id)
            simulator.close()

    def test_copy_buffers_isolates_packets_from_producer_array_mutation(self) -> None:
        shared_rgb = np.zeros((4, 4, 3), dtype=np.uint8)
        shared_qpos = np.array([0.1, 0.2], dtype=np.float64)
        step = 0

        def mutating_producer(_stream: str, _ts: float) -> dict[str, object]:
            nonlocal step
            step += 1
            shared_rgb.fill(step)
            shared_qpos[:] = [float(step), float(step) * 2.0]
            return {"rgb": shared_rgb, "state": {"qpos": shared_qpos}}

        runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.01)
        runtime.register_stream(
            "camera.front.rgb",
            rate_hz=100.0,
            producer=mutating_producer,
            capacity=4,
        )
        runtime.reset(episode_id="ep-copy")
        # First tick advances 0.0 -> 0.01s, capturing both t=0.00 (step=1) and t=0.01 (step=2).
        runtime.tick()
        latest_packet = runtime.get_latest("camera.front.rgb")
        self.assertIsNotNone(latest_packet)
        self.assertEqual(int(latest_packet.payload["rgb"][0, 0, 0]), 2)

        # Mutate the producer's backing buffers on a subsequent tick (step=3) and in-place (255).
        runtime.tick()
        shared_rgb.fill(255)
        shared_qpos[:] = [-9.0, -9.0]

        packets = runtime.poll("camera.front.rgb")
        self.assertEqual(len(packets), 3)
        self.assertTrue(np.all(packets[0].payload["rgb"] == 1))
        np.testing.assert_allclose(packets[0].payload["state"]["qpos"], [1.0, 2.0])
        self.assertTrue(np.all(packets[1].payload["rgb"] == 2))
        np.testing.assert_allclose(packets[1].payload["state"]["qpos"], [2.0, 4.0])
        self.assertTrue(np.all(packets[2].payload["rgb"] == 3))
        np.testing.assert_allclose(packets[2].payload["state"]["qpos"], [3.0, 6.0])

    def test_client_read_snapshot_forwards_optional_anchor_stream(self) -> None:
        extra_modules: dict[str, object] = {}
        if "msgpack_numpy" not in sys.modules:
            try:
                importlib.import_module("msgpack_numpy")
            except ModuleNotFoundError:
                stub = types.ModuleType("msgpack_numpy")
                stub.encode = lambda obj: obj  # type: ignore[attr-defined]
                stub.decode = lambda obj: obj  # type: ignore[attr-defined]
                extra_modules["msgpack_numpy"] = stub
        if "msgpack" not in sys.modules:
            try:
                importlib.import_module("msgpack")
            except ModuleNotFoundError:
                extra_modules["msgpack"] = types.ModuleType("msgpack")

        with patch.dict(sys.modules, extra_modules):
            client_mod = importlib.import_module("async_client.client")
            client = client_mod.AsyncSimClient("ws://127.0.0.1:8765")
            with patch.object(client, "request", new_callable=AsyncMock) as req_mock:
                req_mock.return_value = {"packets": {}}
                asyncio.run(
                    client.read_snapshot(
                        ["proprio", "camera.front.rgb"],
                        sim_ts=0.05,
                        anchor_stream="proprio",
                    )
                )
                req_mock.assert_awaited_once_with(
                    "read_snapshot",
                    {
                        "streams": ["proprio", "camera.front.rgb"],
                        "sim_ts": 0.05,
                        "anchor_stream": "proprio",
                    },
                )


if __name__ == "__main__":
    unittest.main()
