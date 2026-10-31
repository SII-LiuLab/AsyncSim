from __future__ import annotations

import asyncio
from threading import Thread, current_thread
import time
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np

from async_client import AsyncSimClient, AsyncSimRemoteError
import async_client.client as client_module
from async_runtime.clock import DeterministicClock
from async_runtime.episode import AsyncEpisodeRuntime
from async_runtime.canonical_command import CanonicalCommand
from async_server.protocol import Request
from async_server.runtime import SimulatorLoop
from async_server.server import AsyncSimServer
from async_server.errors import UnstableLayoutError
from async_server.transport import WebSocketTransport, WebSocketTransportThread


def make_runtime() -> AsyncEpisodeRuntime:
    runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.01)
    runtime.register_stream("proprio", 100.0, lambda stream, ts: {"stream": stream, "ts": ts}, capacity=16)
    runtime.register_stream("camera.front.rgb", 20.0, lambda _stream, ts: {"frame_ts": ts}, capacity=4)
    runtime.set_command_handlers({"arm": 1}, lambda _command: None)
    runtime.set_result_provider(lambda: {"success_rate": 0.0, "score": 25.0, "episode_count": 1})
    return runtime


def wait_until(predicate, timeout_s: float = 1.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.001)
    raise AssertionError("condition was not met before timeout")


class MsgpackCodecTests(unittest.TestCase):
    def test_retired_environment_routing_is_rejected_before_reset(self) -> None:
        simulator = SimulatorLoop(make_runtime())
        simulator.call = lambda operation, **payload: simulator._dispatch(operation, payload)
        server = AsyncSimServer(simulator)
        session = server.open_session()
        for index in (1, -1, True):
            with self.subTest(env_index=index):
                response = server.handle(session.session_id, Request(str(index), "reset", {"env_index": index}))
                self.assertFalse(response.ok)
                self.assertEqual(response.error["code"], "invalid_request")
        self.assertIsNone(simulator.runtime.episode_id)
        response = server.handle(session.session_id, Request("single-reset", "reset", {"seed": 0}))
        self.assertTrue(response.ok)

    def test_numpy_array_round_trip_preserves_shape_and_dtype(self) -> None:
        from async_server.transport import MsgpackCodec

        array = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
        decoded = MsgpackCodec.decode(MsgpackCodec.encode({"image": array}))

        self.assertIsInstance(decoded["image"], np.ndarray)
        self.assertEqual(decoded["image"].dtype, np.uint8)
        np.testing.assert_array_equal(decoded["image"], array)


class ClientCompatibilityTests(unittest.IsolatedAsyncioTestCase):
    async def test_heartbeat_allows_the_configured_rpc_deadline(self) -> None:
        for timeout_s, expected in ((10, 20), (900, 900)):
            with self.subTest(timeout_s=timeout_s), patch.object(
                client_module, "connect", new_callable=AsyncMock,
            ) as connect:
                client = AsyncSimClient("ws://127.0.0.1:8765", timeout_s=timeout_s)
                await client.connect()
                self.assertEqual(connect.await_args.kwargs["ping_timeout"], expected)
                self.assertEqual(client.timeout_s, timeout_s)

    async def test_server_heartbeat_remains_bounded_and_configurable(self) -> None:
        with patch("async_server.transport.serve", new_callable=AsyncMock) as serve:
            transport = WebSocketTransport(None, ping_timeout_s=900)
            await transport.start()
            self.assertEqual(serve.await_args.kwargs["ping_timeout"], 900)
        for invalid in (0, -1, float("inf"), float("nan")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                WebSocketTransport(None, ping_timeout_s=invalid)

    async def test_proxy_option_is_only_passed_when_supported(self) -> None:
        for supports_proxy in (False, True):
            with self.subTest(supports_proxy=supports_proxy):
                with patch.object(client_module, "_CONNECT_SUPPORTS_PROXY", supports_proxy), patch.object(
                    client_module, "connect", new_callable=AsyncMock,
                ) as connect:
                    connect.return_value.close = AsyncMock()
                    client = AsyncSimClient("ws://127.0.0.1:8765")
                    await client.connect()
                    self.assertEqual("proxy" in connect.await_args.kwargs, supports_proxy)
                    if supports_proxy:
                        self.assertIsNone(connect.await_args.kwargs["proxy"])
                    await client.disconnect()


class SimulatorLoopTests(unittest.TestCase):
    def test_runtime_factory_runs_inside_simulator_thread(self) -> None:
        factory_threads = []

        def factory() -> AsyncEpisodeRuntime:
            factory_threads.append(current_thread().name)
            return make_runtime()

        simulator = SimulatorLoop(factory, tick_interval_s=0.001)
        simulator.start()
        try:
            self.assertEqual(factory_threads, ["asyncsim-simulator"])
            self.assertTrue(simulator.call("health")["ready"])
        finally:
            simulator.close()

    def test_runtime_close_handlers_run_once_in_simulator_thread(self) -> None:
        closed = []

        def factory() -> AsyncEpisodeRuntime:
            runtime = make_runtime()
            runtime.add_close_handler(lambda: closed.append(current_thread().name))
            return runtime

        simulator = SimulatorLoop(factory, tick_interval_s=0.001)
        simulator.start()
        simulator.close()
        simulator.close()

        self.assertEqual(closed, ["asyncsim-simulator"])

    def test_run_forever_owns_runtime_on_calling_thread(self) -> None:
        factory_threads = []
        closed = []

        def factory() -> AsyncEpisodeRuntime:
            factory_threads.append(current_thread().name)
            runtime = make_runtime()
            runtime.add_close_handler(lambda: closed.append(current_thread().name))
            return runtime

        simulator = SimulatorLoop(factory, tick_interval_s=0.001)
        observed = []

        def client() -> None:
            wait_until(lambda: simulator.running)
            observed.append(simulator.call("health")["ready"])
            simulator.request_stop()

        client_thread = Thread(target=client, name="test-network")
        client_thread.start()
        simulator.run_forever()
        client_thread.join(1.0)

        self.assertFalse(client_thread.is_alive())
        self.assertEqual(factory_threads, ["MainThread"])
        self.assertEqual(closed, ["MainThread"])
        self.assertEqual(observed, [True])

    def test_loop_runs_multiple_episodes_and_clears_buffers(self) -> None:
        simulator = SimulatorLoop(make_runtime(), tick_interval_s=0.001)
        simulator.start()
        try:
            first = simulator.call("reset", seed=1)
            wait_until(lambda: simulator.call("health")["episode"]["sim_ts"] >= 0.03)
            packets = simulator.call("poll", expected_episode=first["episode_id"], stream="proprio")
            self.assertGreaterEqual(len(packets), 3)

            second = simulator.call("reset", seed=2)
            self.assertNotEqual(first["episode_id"], second["episode_id"])
            second_packets = simulator.call("poll", expected_episode=second["episode_id"], stream="proprio")
            self.assertTrue(second_packets)
            self.assertEqual({packet["episode_id"] for packet in second_packets}, {second["episode_id"]})
            self.assertEqual(second_packets[0]["seq"], 0)
            metrics = simulator.call("get_metrics", expected_episode=second["episode_id"])
            self.assertEqual(metrics["runtime"]["commands"]["submitted"], 0)
        finally:
            simulator.close()


class ServerDispatchTests(unittest.TestCase):
    def setUp(self) -> None:
        self.simulator = SimulatorLoop(make_runtime(), tick_interval_s=0.001)
        self.simulator.start()
        self.server = AsyncSimServer(self.simulator)
        self.session = self.server.open_session()

    def tearDown(self) -> None:
        self.server.disconnect(self.session.session_id)
        self.simulator.close()

    def request(self, request_id: str, operation: str, payload=None):
        return self.server.handle(self.session.session_id, Request(request_id, operation, payload or {}))

    def test_request_id_is_idempotent_and_reuse_is_rejected(self) -> None:
        first = self.request("reset-1", "reset", {"seed": 7})
        duplicate = self.request("reset-1", "reset", {"seed": 7})
        self.assertEqual(first, duplicate)

        conflicting = self.request("reset-1", "reset", {"seed": 8})
        self.assertFalse(conflicting.ok)
        self.assertEqual(conflicting.error["code"], "duplicate_request")

    def test_unstable_layout_returns_error_without_dropping_session(self) -> None:
        def fail_reset() -> None:
            raise UnstableLayoutError("saved scene is unstable; unstable_envs=[0]")

        self.simulator.runtime.add_reset_handler(fail_reset)
        response = self.request("unstable", "reset", {"seed": 2})
        self.assertFalse(response.ok)
        self.assertEqual(response.error["code"], "unstable_layout")
        self.assertEqual(response.error["type"], "UnstableLayoutError")
        self.assertIsNone(self.session.episode_id)
        self.assertTrue(self.request("health", "health").ok)

    def test_unknown_stream_and_invalid_command_return_errors(self) -> None:
        self.assertTrue(self.request("reset", "reset").ok)
        unknown = self.request("subscribe", "subscribe", {"streams": ["missing"]})
        self.assertFalse(unknown.ok)
        self.assertEqual(unknown.error["code"], "unknown_stream")

        invalid = self.request("command", "submit_command", {"command": {"command_seq": 1}})
        self.assertFalse(invalid.ok)
        self.assertEqual(invalid.error["code"], "invalid_request")

        unsupported = self.server.handle_raw(self.session.session_id, {
            "request_id": "legacy", "op": "submit_action", "payload": {}, "version": "v1",
        })
        self.assertFalse(unsupported.ok)
        self.assertEqual(unsupported.error["code"], "invalid_request")

    def test_recording_directory_requires_server_root_and_cannot_escape_it(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            allowed = root / "episode"
            allowed.mkdir()
            denied = self.request("recording-denied", "reset", {
                "recording_directory": str(allowed),
            })
            self.assertEqual(denied.error["code"], "invalid_request")

            server = AsyncSimServer(self.simulator, recording_root=root)
            session = server.open_session()
            try:
                def request(request_id, recording_directory):
                    return server.handle(session.session_id, Request(request_id, "reset", {
                        "recording_directory": str(recording_directory),
                    }))

                self.assertFalse(request("relative", "episode").ok)
                self.assertFalse(request("escaped", Path(directory).parent).ok)
                accepted = request("accepted", allowed)
                self.assertTrue(accepted.ok)
                self.assertEqual(self.simulator.runtime.recording_directory, str(allowed.resolve()))
            finally:
                server.disconnect(session.session_id)


class ThreadedTransportTests(unittest.TestCase):
    def test_network_thread_does_not_call_kits_global_asyncio_run(self) -> None:
        simulator = SimulatorLoop(make_runtime(), tick_interval_s=0.001)
        simulator.start()
        transport = WebSocketTransportThread(
            WebSocketTransport(AsyncSimServer(simulator), port=0), startup_timeout_s=2.0,
        )
        try:
            with patch("asyncio.run", side_effect=AssertionError("Kit main loop must remain untouched")):
                transport.start()
                self.assertTrue(transport.running)
                transport.close()
        finally:
            simulator.close()

    def test_transport_can_run_on_a_dedicated_network_thread(self) -> None:
        simulator = SimulatorLoop(make_runtime(), tick_interval_s=0.001)
        simulator.start()
        transport = WebSocketTransportThread(
            WebSocketTransport(AsyncSimServer(simulator), port=0),
            startup_timeout_s=2.0,
        )
        transport.start()

        async def read_health() -> dict:
            async with AsyncSimClient(transport.uri) as client:
                return await client.health()

        try:
            health = asyncio.run(read_health())
            self.assertTrue(health["ready"])
        finally:
            transport.close()
            simulator.close()


class TransportClientTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.runtime = make_runtime()
        self.simulator = SimulatorLoop(self.runtime, tick_interval_s=0.001)
        self.simulator.start()
        self.transport = WebSocketTransport(AsyncSimServer(self.simulator), port=0)
        await self.transport.start()

    async def asyncTearDown(self) -> None:
        await self.transport.close()
        self.simulator.close()

    async def wait_latest(self, client: AsyncSimClient, stream: str) -> dict:
        for _ in range(100):
            packet = await client.get_latest(stream)
            if packet is not None:
                return packet
            await asyncio.sleep(0.002)
        self.fail(f"stream {stream!r} did not produce a packet")

    async def test_websocket_msgpack_round_trip_and_reconnect(self) -> None:
        first = AsyncSimClient(self.transport.uri)
        await first.connect()
        health = await first.health()
        self.assertTrue(health["ready"])
        self.assertEqual(set(health["registered_streams"]), {"proprio", "camera.front.rgb"})

        episode = await first.reset(seed=11)
        await first.subscribe(["proprio"])
        packet = await self.wait_latest(first, "proprio")
        self.assertEqual(packet["episode_id"], episode["episode_id"])
        result = await first.get_result()
        self.assertEqual(result["result"]["score"], 25.0)

        now = (await first.health())["episode"]["sim_ts"]
        command = CanonicalCommand(
            episode["episode_id"], 1, now, now, now + 1.0, "test", "joint_position", {"arm": (0.0,)},
        )
        ack = await first.submit_command(command)
        self.assertTrue(ack["accepted"])
        duplicate = await first.submit_command(command)
        self.assertTrue(duplicate["accepted"])
        self.assertEqual(duplicate["reason"], "duplicate")

        await first.disconnect()
        await asyncio.sleep(0.01)

        second = AsyncSimClient(self.transport.uri)
        await second.connect()
        for _ in range(100):
            reconnected_health = await second.health()
            if reconnected_health["episode"]["state"] == "safe_hold":
                break
            await asyncio.sleep(0.002)
        else:
            self.fail("disconnect did not move runtime into safe_hold")

        second_episode = await second.reset(seed=12)
        self.assertNotEqual(episode["episode_id"], second_episode["episode_id"])
        await second.subscribe(["proprio"])
        second_packet = await self.wait_latest(second, "proprio")
        self.assertEqual(second_packet["episode_id"], second_episode["episode_id"])
        metrics = await second.get_metrics()
        self.assertEqual(metrics["episode_id"], second_episode["episode_id"])
        await second.close()

    async def test_unsubscribed_stream_is_a_structured_remote_error(self) -> None:
        async with AsyncSimClient(self.transport.uri) as client:
            await client.reset()
            with self.assertRaises(AsyncSimRemoteError) as caught:
                await client.get_latest("proprio")
            self.assertEqual(caught.exception.code, "invalid_request")


if __name__ == "__main__":
    unittest.main()
