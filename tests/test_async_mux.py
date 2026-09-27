from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from pathlib import Path
import tempfile
from typing import Any
import unittest

from async_client import AsyncSimClient
from async_mux import (
    AsyncMuxInterface,
    FallbackMode,
    LegacyObservationAdapter,
    LegacyPolicyAdapter,
    ObservationUnavailableError,
    StreamRequirement,
)
from async_runtime.clock import DeterministicClock
from async_runtime.episode import AsyncEpisodeRuntime
from async_runtime.packet import ActionPacket
from async_server.runtime import SimulatorLoop
from async_server.server import AsyncSimServer
from async_server.transport import WebSocketTransport


def packet(
    episode_id: str,
    stream: str,
    seq: int,
    capture_ts: float,
    payload: Any,
    *,
    available_ts: float | None = None,
) -> dict[str, Any]:
    return {
        "episode_id": episode_id,
        "stream": stream,
        "seq": seq,
        "capture_ts": capture_ts,
        "available_ts": capture_ts if available_ts is None else available_ts,
        "wall_ts_ns": 0,
        "payload": payload,
        "metadata": {},
    }


class InMemoryBackend:
    def __init__(self) -> None:
        self.episode_id: str | None = None
        self.sim_ts = 0.0
        self.packets: dict[str, list[dict[str, Any]]] = {}
        self.subscriptions: tuple[str, ...] = ()
        self.actions: list[ActionPacket] = []
        self.reset_count = 0
        self.closed = False

    async def connect(self):
        return self

    async def health(self) -> dict[str, Any]:
        episode = None
        if self.episode_id is not None:
            episode = {"episode_id": self.episode_id, "state": "running", "sim_ts": self.sim_ts, "seed": None}
        return {"ready": True, "episode": episode, "registered_streams": list(self.packets)}

    async def reset(self, *, seed: int | None = None, episode_id: str | None = None) -> dict[str, Any]:
        self.reset_count += 1
        self.episode_id = episode_id or f"episode-{self.reset_count}"
        self.sim_ts = 0.0
        self.actions.clear()
        self.subscriptions = ()
        return {"episode_id": self.episode_id, "state": "ready", "sim_ts": 0.0, "seed": seed}

    async def subscribe(self, streams: Sequence[str]) -> dict[str, Any]:
        self.subscriptions = tuple(streams)
        return {"episode_id": self.episode_id, "streams": list(streams)}

    async def poll(
        self,
        stream: str,
        *,
        after_seq: int | None = None,
        sim_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        read_ts = self.sim_ts if sim_ts is None else sim_ts
        return [
            value
            for value in self.packets.get(stream, [])
            if value["available_ts"] <= read_ts and (after_seq is None or value["seq"] > after_seq)
        ]

    async def get_latest(self, stream: str, *, sim_ts: float | None = None) -> dict[str, Any] | None:
        values = await self.poll(stream, sim_ts=sim_ts)
        return None if not values else max(values, key=lambda value: (value["capture_ts"], value["seq"]))

    async def submit_action(
        self,
        action: ActionPacket | Mapping[str, Any],
        *,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        value = action if isinstance(action, ActionPacket) else ActionPacket.from_dict(action)
        self.actions.append(value)
        return {
            "request_id": request_id or f"action-{value.seq}",
            "episode_id": value.episode_id,
            "seq": value.seq,
            "accepted": True,
            "reason": "",
        }

    async def get_metrics(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "sim_ts": self.sim_ts,
            "streams": {stream: {"size": len(values)} for stream, values in self.packets.items()},
            "runtime": {"streams": {stream: {"reads": 1} for stream in self.packets}},
        }

    async def get_result(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "state": "running",
            "sim_ts": self.sim_ts,
            "result": {"success_rate": 0.0, "score": 25.0, "episode_count": 1},
        }

    async def close(self) -> None:
        self.closed = True


class ObservationMuxTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.backend = InMemoryBackend()
        self.mux = AsyncMuxInterface(self.backend)
        await self.mux.reset(seed=3, episode_id="episode-test")
        self.backend.sim_ts = 1.0
        self.backend.packets = {
            "proprio": [packet("episode-test", "proprio", 2, 0.9, {0: {"arm_joint_state": [1, 2]}})],
            "camera.front.rgb": [
                packet("episode-test", "camera.front.rgb", 4, 0.7, {0: "rgb-frame"}, available_ts=0.8)
            ],
            "language.instruction": [],
        }
        await self.mux.subscribe(
            [
                "proprio",
                StreamRequirement("camera.front.rgb", fallback=FallbackMode.PREVIOUS),
                StreamRequirement(
                    "language.instruction",
                    fallback=FallbackMode.DEFAULT,
                    default_value={0: "insert the key"},
                ),
            ]
        )

    async def test_snapshot_preserves_independent_timestamps_and_fallbacks(self) -> None:
        snapshot = await self.mux.snapshot(sim_ts=1.0)
        self.assertAlmostEqual(snapshot.frames["proprio"].selection.age_s, 0.1)
        self.assertAlmostEqual(snapshot.frames["camera.front.rgb"].selection.age_s, 0.3)
        self.assertEqual(snapshot.frames["language.instruction"].selection.source, "default")

        repeated = await self.mux.snapshot(sim_ts=1.0)
        self.assertEqual(repeated.frames["proprio"].selection.source, "previous")
        self.backend.packets["camera.front.rgb"] = []
        fallback = await self.mux.snapshot(sim_ts=1.1)
        self.assertEqual(fallback.frames["camera.front.rgb"].selection.source, "previous")
        self.assertEqual(len(self.mux.audit.snapshots), 3)

        with tempfile.TemporaryDirectory() as directory:
            path = self.mux.audit.write_json(Path(directory) / "audit.json")
            self.assertIn('"snapshot_id": 2', path.read_text(encoding="utf-8"))

    async def test_missing_required_stream_is_rejected(self) -> None:
        self.backend.packets["proprio"] = []
        with self.assertRaises(ObservationUnavailableError):
            await self.mux.snapshot(sim_ts=1.0)

    async def test_reset_resubscribes_and_rejects_old_episode_packets(self) -> None:
        await self.mux.reset(episode_id="episode-next")
        self.assertEqual(
            self.backend.subscriptions,
            ("proprio", "camera.front.rgb", "language.instruction"),
        )
        self.backend.sim_ts = 1.0
        with self.assertRaisesRegex(ValueError, "packet episode"):
            await self.mux.snapshot(sim_ts=1.0)

    async def test_legacy_observation_restores_robodojo_shape(self) -> None:
        snapshot = await self.mux.snapshot(sim_ts=1.0)
        batch = LegacyObservationAdapter().convert(snapshot)
        observation = batch.observation(0)
        self.assertEqual(observation["state"]["arm_joint_state"], [1, 2])
        self.assertEqual(observation["vision"]["front"]["color"], "rgb-frame")
        self.assertEqual(observation["instruction"], "insert the key")
        self.assertEqual(batch.timing_metadata()["selections"][0]["stream"], "proprio")


class ActionMuxTests(unittest.IsolatedAsyncioTestCase):
    async def test_actions_receive_monotonic_sequences_and_are_audited(self) -> None:
        backend = InMemoryBackend()
        mux = AsyncMuxInterface(backend)
        await mux.reset(episode_id="episode-action")
        backend.sim_ts = 2.0

        explicit = await mux.submit_action({"target": 5}, issued_ts=1.5, apply_after=1.7, seq=4)
        automatic = await mux.submit_action({"target": 6})

        self.assertEqual(explicit["seq"], 4)
        self.assertEqual(automatic["seq"], 5)
        self.assertEqual(backend.actions[1].issued_ts, 2.0)
        self.assertEqual([event.seq for event in mux.audit.actions], [4, 5])
        self.assertTrue(all(event.accepted for event in mux.audit.actions))


class FakeLegacyModelClient:
    def __init__(self, *, batch: bool = False) -> None:
        self.batch = batch
        self.calls = []

    def call(self, func_name=None, obs=None, **kwargs):
        self.calls.append((func_name, obs, kwargs))
        if func_name == "get_action":
            return [{"target": 1}, {"target": 2}]
        if func_name == "get_action_batch":
            return [[{"target": 1}], [{"target": 2}]]
        return None


class LegacyPolicyAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_single_policy_uses_mux_snapshot_and_submits_action_chunk(self) -> None:
        backend = InMemoryBackend()
        backend.packets = {"proprio": []}
        mux = AsyncMuxInterface(backend)
        model = FakeLegacyModelClient()
        policy = LegacyPolicyAdapter(mux, model)
        await policy.reset(episode_id="episode-policy")
        backend.sim_ts = 0.5
        backend.packets["proprio"] = [packet("episode-policy", "proprio", 0, 0.4, {0: {"arm_joint_state": [0]}})]
        await mux.subscribe(["proprio"])

        result = await policy.infer_and_submit()

        self.assertEqual([call[0] for call in model.calls], ["reset", "update_obs", "get_action"])
        self.assertEqual(result.observations.observation(0)["state"]["arm_joint_state"], [0])
        self.assertEqual(
            backend.actions[0].action,
            {"env_actions": {0: [{"target": 1}, {"target": 2}]}},
        )

    async def test_batch_policy_preserves_environment_action_sequences(self) -> None:
        backend = InMemoryBackend()
        backend.packets = {"proprio": []}
        mux = AsyncMuxInterface(backend)
        model = FakeLegacyModelClient(batch=True)
        policy = LegacyPolicyAdapter(mux, model, env_indices=(0, 1), batch=True)
        await policy.reset(episode_id="episode-batch")
        backend.sim_ts = 0.5
        backend.packets["proprio"] = [
            packet(
                "episode-batch",
                "proprio",
                0,
                0.4,
                {0: {"arm_joint_state": [0]}, 1: {"arm_joint_state": [1]}},
            )
        ]
        await mux.subscribe(["proprio"])

        await policy.infer_and_submit()

        self.assertEqual(backend.actions[0].action["env_actions"], {0: [{"target": 1}], 1: [{"target": 2}]})
        self.assertEqual(model.calls[-1], ("get_action_batch", [0, 1], {}))


def make_transport_runtime() -> AsyncEpisodeRuntime:
    runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.01)
    runtime.register_stream(
        "proprio",
        100.0,
        lambda _stream, ts: {0: {"arm_joint_state": [ts]}},
        capacity=16,
    )
    return runtime


class TransportMuxTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.simulator = SimulatorLoop(make_transport_runtime, tick_interval_s=0.001)
        self.simulator.start()
        self.transport = WebSocketTransport(AsyncSimServer(self.simulator), port=0)
        await self.transport.start()

    async def asyncTearDown(self) -> None:
        await self.transport.close()
        self.simulator.close()

    async def test_mux_runs_through_real_websocket_transport(self) -> None:
        async with AsyncMuxInterface(AsyncSimClient(self.transport.uri)) as mux:
            episode = await mux.reset(seed=9)
            await mux.subscribe(["proprio"])
            for _ in range(100):
                try:
                    snapshot = await mux.snapshot()
                    break
                except ObservationUnavailableError:
                    await asyncio.sleep(0.002)
            else:
                self.fail("ManiMux did not receive a stream packet")
            self.assertEqual(snapshot.episode_id, episode["episode_id"])
            self.assertEqual(snapshot.frames["proprio"].selection.source, "fresh")
            ack = await mux.submit_action({"target": [0.0]})
            self.assertTrue(ack["accepted"])
            metrics = await mux.get_stream_metrics()
            self.assertIn("proprio", metrics["streams"])


if __name__ == "__main__":
    unittest.main()
