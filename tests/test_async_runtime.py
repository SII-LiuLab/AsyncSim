from __future__ import annotations

import time
import unittest

from async_runtime.action_buffer import ActionBuffer, StaleActionError
from async_runtime.clock import DeterministicClock, RealtimeClock
from async_runtime.episode import AsyncEpisodeRuntime, EpisodeState
from async_runtime.latency import LatencyModel
from async_runtime.packet import ActionPacket, DuplicateSequenceError, PacketValidationError, StreamPacket
from async_runtime.protocol import ProtocolError, Request, Response
from async_runtime.scheduler import StreamScheduler
from async_runtime.stream_buffer import BufferOverflowError, StreamBuffer


def stream_packet(
    seq: int,
    capture_ts: float,
    available_ts: float | None = None,
    stream: str = "camera.front.rgb",
) -> StreamPacket:
    return StreamPacket(
        episode_id="episode-1",
        stream=stream,
        seq=seq,
        capture_ts=capture_ts,
        available_ts=capture_ts if available_ts is None else available_ts,
        payload={"seq": seq},
    )


def action_packet(
    seq: int,
    issued_ts: float = 0.0,
    apply_after: float | None = None,
    expires_at: float | None = None,
    hold: bool = True,
    episode_id: str = "episode-1",
) -> ActionPacket:
    return ActionPacket(
        episode_id=episode_id,
        seq=seq,
        issued_ts=issued_ts,
        apply_after=issued_ts if apply_after is None else apply_after,
        expires_at=expires_at,
        action={"position": [seq]},
        hold=hold,
    )


class ClockTests(unittest.TestCase):
    def test_deterministic_clock_is_manually_advanced(self) -> None:
        clock = DeterministicClock(start_ts=1.0)
        clock.advance(0.25)
        self.assertAlmostEqual(clock.now(), 1.25)
        clock.sleep_until(2.0)
        self.assertEqual(clock.now(), 2.0)
        with self.assertRaises(ValueError):
            clock.sleep_until(1.9)

    def test_realtime_clock_uses_monotonic_progress(self) -> None:
        clock = RealtimeClock(speed_factor=100.0)
        start = clock.now()
        time.sleep(0.002)
        self.assertGreater(clock.now(), start)
        clock.reset(start_ts=5.0)
        self.assertGreaterEqual(clock.now(), 5.0)
        clock.sleep_until(4.0)


class PacketTests(unittest.TestCase):
    def test_stream_packet_round_trip(self) -> None:
        packet = stream_packet(3, 1.0, 1.1)
        self.assertEqual(StreamPacket.from_dict(packet.to_dict()), packet)

    def test_packet_rejects_time_travel(self) -> None:
        with self.assertRaises(PacketValidationError):
            stream_packet(1, 2.0, 1.0)
        with self.assertRaises(PacketValidationError):
            action_packet(1, issued_ts=2.0, apply_after=1.0)


class StreamBufferTests(unittest.TestCase):
    def test_latest_only_returns_visible_packets(self) -> None:
        buffer = StreamBuffer("camera.front.rgb", capacity=4)
        buffer.push(stream_packet(0, 0.0, 0.2))
        buffer.push(stream_packet(1, 0.1, 0.3))
        self.assertIsNone(buffer.latest_before(0.1))
        self.assertEqual(buffer.latest_before(0.25).seq, 0)
        self.assertEqual(buffer.latest_before(0.3).seq, 1)

    def test_drop_old_and_duplicate_semantics(self) -> None:
        buffer = StreamBuffer("camera.front.rgb", capacity=2, overflow="drop_old")
        first = stream_packet(0, 0.0)
        buffer.push(first)
        self.assertFalse(buffer.push(first))
        buffer.push(stream_packet(1, 0.1))
        buffer.push(stream_packet(2, 0.2))
        self.assertEqual([packet.seq for packet in buffer.packets()], [1, 2])
        self.assertEqual(buffer.stats().dropped_old, 1)
        with self.assertRaises(DuplicateSequenceError):
            buffer.push(first)

    def test_accepts_first_delivery_of_out_of_order_sequence(self) -> None:
        buffer = StreamBuffer("camera.front.rgb", capacity=4)
        later_capture = stream_packet(1, 0.1, 0.1)
        delayed_earlier_capture = stream_packet(0, 0.0, 0.2)

        self.assertTrue(buffer.push(later_capture))
        self.assertTrue(buffer.push(delayed_earlier_capture))
        self.assertEqual(buffer.latest_before(0.2).seq, 0)

    def test_overflow_error_and_available_poll(self) -> None:
        buffer = StreamBuffer("proprio", capacity=1, overflow="error")
        buffer.push(stream_packet(0, 0.0, stream="proprio"))
        with self.assertRaises(BufferOverflowError):
            buffer.push(stream_packet(1, 0.1, stream="proprio"))
        self.assertEqual(buffer.stats().pushed, 1)
        buffer.reset()
        self.assertTrue(buffer.push(stream_packet(1, 0.1, stream="proprio")))
        self.assertEqual(buffer.available(0.2, after_seq=-1)[0].seq, 1)


class ActionBufferTests(unittest.TestCase):
    def test_latest_wins_and_hold(self) -> None:
        buffer = ActionBuffer(policy="latest_wins")
        buffer.submit(action_packet(1, apply_after=0.0))
        buffer.submit(action_packet(2, apply_after=0.0))
        self.assertEqual(buffer.consume(0.0).seq, 2)
        self.assertEqual(buffer.consume(0.1).seq, 2)

    def test_fifo_preserves_ready_order(self) -> None:
        buffer = ActionBuffer(policy="fifo")
        buffer.submit(action_packet(1, apply_after=0.0))
        buffer.submit(action_packet(2, apply_after=0.0))
        self.assertEqual(buffer.consume(0.0).seq, 1)
        self.assertEqual(buffer.consume(0.0).seq, 2)

    def test_expire_and_reject_stale_sequence(self) -> None:
        buffer = ActionBuffer()
        buffer.submit(action_packet(3, apply_after=0.0, expires_at=0.5))
        self.assertIsNone(buffer.consume(0.5))
        with self.assertRaises(StaleActionError):
            buffer.submit(action_packet(2))
        self.assertEqual(buffer.stats().expired, 1)


class LatencyAndSchedulerTests(unittest.TestCase):
    def test_latency_replay_is_deterministic(self) -> None:
        first = LatencyModel(latency_s=0.1, jitter_s=0.02, seed=7)
        second = LatencyModel(latency_s=0.1, jitter_s=0.02, seed=7)
        self.assertEqual(
            [first.sample_available_ts(i * 0.1) for i in range(8)],
            [second.sample_available_ts(i * 0.1) for i in range(8)],
        )

    def test_stream_scheduler_emits_independent_rates(self) -> None:
        scheduler = StreamScheduler()
        scheduler.register("proprio", 100.0)
        scheduler.register("camera", 10.0)
        events = scheduler.tick(0.1)
        proprio = [event for event in events if event.stream == "proprio"]
        camera = [event for event in events if event.stream == "camera"]
        self.assertEqual(len(proprio), 11)
        self.assertEqual(len(camera), 2)


class ProtocolTests(unittest.TestCase):
    def test_request_and_response_round_trip(self) -> None:
        request = Request("r1", "get_latest", {"stream": "proprio"})
        self.assertEqual(Request.from_dict(request.to_dict()), request)
        response = Response("r1", True, {"seq": 3})
        self.assertEqual(Response.from_dict(response.to_dict()), response)

    def test_protocol_rejects_unknown_operation_and_bad_response(self) -> None:
        with self.assertRaises(ProtocolError):
            Request("r1", "unknown")
        with self.assertRaises(ProtocolError):
            Response("r1", False)


class RuntimeTests(unittest.TestCase):
    def test_runtime_exposes_task_result_without_leaking_provider_object(self) -> None:
        runtime = AsyncEpisodeRuntime(clock=DeterministicClock())
        result = {"success_rate": 0.5, "score": 75.0}
        runtime.set_result_provider(lambda: result)
        runtime.reset(episode_id="episode-result")

        exposed = runtime.result()

        self.assertEqual(exposed["episode_id"], "episode-result")
        self.assertEqual(exposed["result"], result)
        self.assertIsNot(exposed["result"], result)

    def test_runtime_reset_tick_and_action_application(self) -> None:
        runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.004)
        runtime.register_stream(
            "proprio",
            rate_hz=250.0,
            producer=lambda stream, ts: {"stream": stream, "ts": ts},
            latency=LatencyModel(seed=3),
        )
        applied: list[int] = []
        runtime.set_action_handlers(apply=lambda packet: applied.append(packet.seq))
        info = runtime.reset(seed=4, episode_id="episode-test")
        self.assertEqual(info.state, EpisodeState.READY.value)
        runtime.start()
        ack = runtime.submit_action(action_packet(1, apply_after=0.008, episode_id="episode-test"))
        self.assertTrue(ack.accepted)
        runtime.tick()
        self.assertEqual(applied, [])
        runtime.tick()
        self.assertEqual(applied, [1])
        self.assertEqual(runtime.get_latest("proprio").seq, 2)
        self.assertEqual(runtime.metrics()["state"], EpisodeState.RUNNING.value)

    def test_runtime_reset_clears_stream_and_action_state(self) -> None:
        runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.1)
        runtime.register_stream("proprio", 10.0, lambda _stream, ts: ts)
        runtime.reset(seed=1)
        runtime.tick()
        first_episode = runtime.episode_id
        runtime.reset(seed=2)
        self.assertNotEqual(runtime.episode_id, first_episode)
        self.assertIsNone(runtime.get_latest("proprio"))
        self.assertEqual(runtime.action_buffer.pending(), ())
        self.assertEqual(runtime.metrics()["runtime"]["ticks"], 0)

    def test_runtime_keeps_future_packets_outside_visible_capacity(self) -> None:
        runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.01)
        runtime.register_stream(
            "camera",
            100.0,
            lambda _stream, ts: ts,
            capacity=1,
            latency=LatencyModel(latency_s=0.05),
        )
        runtime.reset()

        for _ in range(20):
            runtime.tick()

        packet = runtime.get_latest("camera")
        self.assertIsNotNone(packet)
        self.assertLessEqual(packet.available_ts, runtime.clock.now() + 1e-12)
        self.assertLessEqual(packet.capture_ts, runtime.clock.now() - 0.05 + 1e-12)
        self.assertGreater(runtime.metrics()["streams"]["camera"]["pending_delivery"], 0)

    def test_runtime_reset_clears_pending_stream_deliveries(self) -> None:
        runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.1)
        runtime.register_stream(
            "camera",
            10.0,
            lambda _stream, ts: ts,
            latency=LatencyModel(latency_s=1.0),
        )
        runtime.reset()
        runtime.tick()
        self.assertGreater(runtime.metrics()["streams"]["camera"]["pending_delivery"], 0)

        runtime.reset()

        self.assertEqual(runtime.metrics()["streams"]["camera"]["pending_delivery"], 0)

    def test_runtime_expired_action_is_recorded(self) -> None:
        runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.1)
        runtime.reset(episode_id="episode-1")
        runtime.start()
        runtime.submit_action(action_packet(1, apply_after=0.0, expires_at=0.05))
        runtime.tick(0.1)
        self.assertEqual(runtime.metrics()["runtime"]["actions"]["expired"], 1)

    def test_runtime_drop_creates_sequence_gap(self) -> None:
        class DropFirstLatency(LatencyModel):
            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def sample_available_ts(self, capture_ts: float) -> float | None:
                self.calls += 1
                return None if self.calls == 1 else capture_ts

            def reset(self, seed: int | None = None) -> None:
                self.calls = 0

        runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.1)
        runtime.register_stream("proprio", 10.0, lambda _stream, ts: ts, latency=DropFirstLatency())
        runtime.reset()
        runtime.tick()
        self.assertEqual(runtime.get_latest("proprio").seq, 1)

    def test_runtime_rejects_future_stream_reads(self) -> None:
        runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.1)
        runtime.register_stream("proprio", 10.0, lambda _stream, ts: ts, latency=LatencyModel(latency_s=1.0))
        runtime.reset()
        runtime.tick()
        self.assertIsNone(runtime.get_latest("proprio"))
        with self.assertRaises(ValueError):
            runtime.get_latest("proprio", sim_ts=1.1)


if __name__ == "__main__":
    unittest.main()
