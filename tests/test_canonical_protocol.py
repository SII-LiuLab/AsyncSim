from __future__ import annotations

import asyncio
import unittest

from async_client import AsyncSimClient
from async_runtime.canonical_command import CanonicalCommand
from async_runtime.clock import DeterministicClock
from async_runtime.episode import AsyncEpisodeRuntime, EpisodeState
from async_runtime.packet import PacketValidationError
from async_runtime.time_bridge import TimeBridge
from async_server.runtime import SimulatorLoop
from async_server.server import AsyncSimServer
from async_server.transport import WebSocketTransport


def command(episode: str, seq: int, **overrides) -> CanonicalCommand:
    fields = {
        "episode_id": episode,
        "command_seq": seq,
        "issued_sim_ts": 0.0,
        "apply_after_sim_ts": 0.02,
        "expires_at_sim_ts": 0.05,
        "plan_id": "plan-1",
        "action_space": "joint_position",
        "groups": {"left_arm": [0.1, 0.2], "right_arm": [0.3, 0.4]},
    }
    fields.update(overrides)
    return CanonicalCommand.from_dict(fields)


def runtime_with_commands(applied: list[int]) -> AsyncEpisodeRuntime:
    runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.01)
    runtime.register_stream("proprio", 100, lambda _name, ts: {"at": ts})
    runtime.register_stream("camera", 20, lambda _name, ts: {"at": ts})
    runtime.set_command_handlers(
        {"left_arm": 2, "right_arm": 2}, lambda item: applied.append(item.command_seq)
    )
    return runtime


class CanonicalRuntimeTests(unittest.TestCase):
    def test_schema_and_bridge(self) -> None:
        item = command("e", 1)
        self.assertEqual(CanonicalCommand.from_dict(item.to_dict()), item)
        for overrides in (
            {"action_space": "ee_pose"},
            {"groups": {"left_arm": [float("nan")]}},
            {"expires_at_sim_ts": 0.02},
            {"command_seq": True},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(PacketValidationError):
                command("e", 1, **overrides)
        bridge = TimeBridge("e", 1.0, 2_000_000_000)
        self.assertEqual(bridge.sim_to_monotonic_ns("e", 1.5), 2_500_000_000)
        with self.assertRaises(ValueError):
            bridge.sim_to_monotonic_ns("other", 1.5)

    def test_snapshot_uses_one_time_for_all_streams(self) -> None:
        runtime = runtime_with_commands([])
        runtime.reset(episode_id="e")
        runtime.tick()
        snapshot = runtime.read_snapshot(("proprio", "camera"))
        self.assertEqual(snapshot["sim_ts"], 0.01)
        self.assertGreater(snapshot["clock_anchor"]["monotonic_ns"], 0)
        self.assertEqual(snapshot["clock_anchor"]["sim_ts"], snapshot["sim_ts"])
        self.assertEqual(snapshot["packets"]["proprio"]["status"], "available")
        self.assertEqual(snapshot["packets"]["camera"]["status"], "available")
        self.assertEqual(snapshot["packets"]["proprio"]["age_s"], 0)
        self.assertAlmostEqual(snapshot["packets"]["camera"]["age_s"], 0.01)
        earlier = runtime.read_snapshot(("proprio",), sim_ts=0.0)
        self.assertIsNone(earlier["packets"]["proprio"]["packet"])
        self.assertEqual(earlier["clock_anchor"]["sim_ts"], 0.01)

    def test_apply_duplicate_expire_and_reset(self) -> None:
        applied: list[int] = []
        runtime = runtime_with_commands(applied)
        runtime.reset(episode_id="e")
        first = command("e", 1)
        self.assertEqual(runtime.submit_command(first)["reason"], "accepted")
        self.assertEqual(runtime.submit_command(first)["reason"], "duplicate")
        self.assertEqual(runtime.submit_command(command("e", 1, plan_id="different"))["reason"], "sequence_conflict")
        self.assertEqual(runtime.submit_command(command("other", 2))["reason"], "episode_mismatch")
        self.assertEqual(runtime.submit_command(command("e", 2, groups={"left_arm": [1]}))["reason"], "group_mismatch")
        runtime.tick()
        self.assertEqual(applied, [])
        runtime.tick()
        self.assertEqual(applied, [1])
        runtime.tick()
        self.assertEqual(applied, [1])
        runtime.tick()
        runtime.tick()
        self.assertEqual(runtime.state, EpisodeState.SAFE_HOLD)
        self.assertEqual(runtime.metrics()["commands"]["expired"], 1)
        runtime.reset(episode_id="e2")
        self.assertEqual(runtime.metrics()["commands"]["expired"], 0)
        self.assertEqual(runtime.submit_command(command("e2", 1))["reason"], "accepted")

    def test_safe_hold_releases_canonical_target(self) -> None:
        released: list[bool] = []
        runtime = runtime_with_commands([])
        runtime.set_command_handlers(
            {"left_arm": 2, "right_arm": 2}, lambda _command: None,
            release=lambda: released.append(True),
        )
        runtime.reset(episode_id="e")
        runtime.submit_command(command("e", 1, apply_after_sim_ts=0.01))
        runtime.tick()
        runtime.safe_hold()
        self.assertEqual(released, [True])
        self.assertIsNone(runtime.command_buffer.held)

    def test_profile_command_delay_applies_single_target_without_chunk_stitching(self) -> None:
        applied = []
        runtime = AsyncEpisodeRuntime(
            clock=DeterministicClock(), physics_dt=0.01, command_delay_s=0.02,
        )
        runtime.set_command_handlers({"left_arm": 2, "right_arm": 2}, lambda item: applied.append(item.command_seq))
        runtime.reset(episode_id="e")
        item = command("e", 1, apply_after_sim_ts=0.01, expires_at_sim_ts=0.08)
        self.assertEqual(runtime.submit_command(item)["reason"], "accepted")
        self.assertEqual(runtime.submit_command(item)["reason"], "duplicate")
        runtime.tick()
        runtime.tick()
        self.assertEqual(applied, [])
        runtime.tick()
        self.assertEqual(applied, [1])
        self.assertEqual(runtime.submit_command(command("e", 2, expires_at_sim_ts=0.035))["reason"], "expired")


class CanonicalTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_round_trip_and_session_guards(self) -> None:
        applied: list[int] = []
        loop = SimulatorLoop(runtime_with_commands(applied), tick_interval_s=0.001)
        loop.start()
        transport = WebSocketTransport(AsyncSimServer(loop), port=0)
        await transport.start()
        try:
            async with AsyncSimClient(transport.uri) as client:
                episode = await client.reset()
                await client.subscribe(["proprio", "camera"])
                snapshot = await client.read_snapshot(["proprio", "camera"])
                self.assertEqual(snapshot["episode_id"], episode["episode_id"])
                self.assertEqual(set(snapshot["packets"]), {"proprio", "camera"})
                now = snapshot["sim_ts"]
                item = command(
                    episode["episode_id"], 1, issued_sim_ts=now,
                    apply_after_sim_ts=now + 1.0, expires_at_sim_ts=now + 2.0,
                )
                ack = await client.submit_command(item)
                self.assertTrue(ack["accepted"])
                duplicate = await client.submit_command(item)
                self.assertEqual(duplicate["reason"], "duplicate")
                await asyncio.sleep(0.01)
                self.assertEqual(applied, [])
        finally:
            await transport.close()
            loop.close()


if __name__ == "__main__":
    unittest.main()
