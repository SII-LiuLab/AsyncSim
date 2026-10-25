"""Control RPC latency against the real canonical command application path."""

from pathlib import Path
import sys
import unittest

import numpy as np

from async_runtime.canonical_command import CanonicalCommand
from async_runtime.clock import DeterministicClock
from async_runtime.episode import AsyncEpisodeRuntime

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manimux"))

from manimux.cli import load_config  # noqa: E402
from manimux.embodiments.asyncsim.robot import AsyncSimCommandRejected  # noqa: E402
from manimux.policies.capabilities import PolicyCapabilities  # noqa: E402
from manimux.runtime.asyncsim import AsyncSimRuntime  # noqa: E402
from manimux.types import InferenceResponse  # noqa: E402


class WallClock:
    def __init__(self):
        self.time_ns = 1_000_000_000

    def now_ns(self):
        return self.time_ns

    def sleep_until_ns(self, target_ns):
        self.time_ns = max(self.time_ns, target_ns)


class RpcClient:
    def __init__(self, clock, *, health_ticks=8):
        self.wall_clock = clock
        self.health_ticks = health_ticks
        self.episode_id = None
        self.commands = []
        self.applied = []
        self.physics_ticks = 0
        self.episode = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=.004)
        self.episode.set_command_handlers(
            {"left_arm": 2, "right_arm": 2},
            lambda command: self.applied.append((command, self.episode.clock.now())),
        )
        self.episode.set_physics_handler(self.physics)
        self.episode.set_result_provider(lambda: {"action_count": len(self.applied)})
        self.episode.register_stream(
            "proprio.joint_state", 250,
            lambda _name, _ts: {0: {"left_joints": [0.0, 1.0], "right_joints": [0.0, 1.0]}},
        )
        self.episode.register_stream(
            "camera.head.rgb", 25,
            lambda _name, _ts: {0: np.zeros((2, 3, 3), dtype=np.uint8)},
        )

    def physics(self, _sim_ts, _dt):
        self.physics_ticks += 1

    def advance(self, ticks):
        for _ in range(ticks):
            self.episode.tick()
            self.wall_clock.time_ns += 4_000_000

    def connect(self):
        pass

    def reset(self, **kwargs):
        info = self.episode.reset(**kwargs)
        self.episode_id = info.episode_id
        return info.to_dict()

    def subscribe(self, streams):
        self.streams = streams

    def read_snapshot(self, streams):
        self.advance(1)
        return self.episode.read_snapshot(tuple(streams))

    def health(self):
        if self.episode_id is not None:
            self.advance(self.health_ticks)
        return {
            "canonical_group_dims": self.episode.command_group_dims,
            "episode": None if self.episode_id is None else self.episode.info().to_dict(),
        }

    def submit_command(self, command):
        self.advance(1)
        self.commands.append(command)
        return self.episode.submit_command(CanonicalCommand.from_dict(command))

    def result(self):
        return self.episode.result()

    def metrics(self):
        return self.episode.metrics()

    def close(self):
        self.episode.close()


class DelayedRampWorker:
    capabilities = PolicyCapabilities()
    is_alive = False

    def __init__(self, client, clock, chunk_steps):
        self.client = client
        self.clock = clock
        self.chunk_steps = chunk_steps
        self.submitted_sim_times = []
        self.finished_sim_times = []
        self.pending = None
        self.wait = 0

    def start(self):
        self.is_alive = True

    def submit_latest(self, request):
        if self.pending is not None:
            raise AssertionError("overlapping serial inference requests")
        self.pending = request
        self.wait = 2
        self.submitted_sim_times.append(self.client.episode.clock.now())

    def poll(self):
        if self.pending is None:
            return None
        if self.wait:
            self.wait -= 1
            return None
        request, self.pending = self.pending, None
        self.finished_sim_times.append(self.client.episode.clock.now())
        gripper = np.ones(self.chunk_steps)
        gripper[1] = 0.0
        groups = {
            name: np.column_stack((100 * request.request_seq + np.arange(self.chunk_steps), gripper))
            for name in request.observation.state.groups
        }
        return InferenceResponse(
            request.session_id, request.request_seq, self.clock.now_ns(), 1.0,
            {"format": "joint", "actions": groups, "action_semantics": "absolute_joint_position"},
            observation_time_ns=request.observation_time_ns,
        )

    def close(self):
        self.is_alive = False


def configuration(chunk_steps=30, alignment="episode"):
    configured = load_config(ROOT / "manimux/manimux/configs/experiments/asyncsim/fake_joint.yaml")
    configured["run"].update(
        simulation_time_timeline=True, skip_unplanned_commands=True, control_period_alignment=alignment,
    )
    configured["robot"]["control_hz"] = 25
    configured["policy"].update(action_dt_s=.04, horizon_policy_steps=chunk_steps)
    configured["policy"]["adapter"]["type"] = "manimux.policy_adapter.joint:JointAdapter"
    configured["inference"]["inference_schedule"] = "serial"
    return configured


class ManiMuxControlTimingTests(unittest.TestCase):
    def test_smooth_serial_wait_holds_last_command_using_the_real_executor_interface(self):
        clock = WallClock()
        client = RpcClient(clock)
        config = configuration()
        config["run"]["skip_unplanned_commands"] = False
        config["executor"]["type"] = "smooth"
        config["executor"]["smooth"]["tracking_mode"] = "braking"
        runtime = AsyncSimRuntime(config, client=client, clock=clock)
        runtime.start()
        try:
            # Feedback and the last emitted target intentionally differ. A gap must
            # not relax the gripper or jump back to measured arm coordinates.
            held = {name: np.array([.1, .5]) for name in client.episode.command_group_dims}
            runtime._last_command = held
            runtime.executor.reset(type(runtime.observe().state)(held, clock.now_ns(), 0))
            runtime.execute(runtime.observe())
            client.advance(1)
            for name, expected in held.items():
                np.testing.assert_array_equal(client.applied[-1][0].groups[name], expected)
            self.assertEqual(client.applied[-1][0].plan_id, "hold")
        finally:
            runtime.close()

    def test_smooth_serial_gap_brakes_without_clearing_command_velocity(self):
        clock = WallClock()
        client = RpcClient(clock)
        config = configuration()
        config["run"]["skip_unplanned_commands"] = False
        config["executor"]["type"] = "smooth"
        smooth = config["executor"]["smooth"]
        smooth.update(tracking_mode="braking", max_velocity=1.5, max_acceleration=5.)
        runtime = AsyncSimRuntime(config, client=client, clock=clock)
        runtime.start()
        try:
            held = {name: np.array([.1, .5]) for name in client.episode.command_group_dims}
            runtime._last_command = held
            runtime.executor.reset(type(runtime.observe().state)(held, clock.now_ns(), 0))
            runtime.executor._previous_velocity = {
                name: np.array([.8, 0.]) for name in held
            }
            previous, velocity = .1, .8
            for _ in range(8):
                runtime.execute(runtime.observe())
                client.advance(1)
                current = next(iter(runtime._last_command.values()))[0]
                actual = (current - previous) / .04
                self.assertLessEqual(abs(actual - velocity), 5. * .04 + 1e-12)
                self.assertGreaterEqual(actual, -1e-12)
                for group in runtime._last_command.values():
                    self.assertEqual(group[1], .5)
                previous, velocity = current, actual
            self.assertAlmostEqual(velocity, 0.)
        finally:
            runtime.close()

    def test_smooth_inference_hold_preserves_a_captured_release(self):
        from manimux.runtime.executors.smooth import SmoothExecutor, smooth_parameters
        from manimux.types import ActionHorizon, RobotState

        executor = SmoothExecutor(smooth_parameters(
            tracking_mode="braking",
            gripper={"mode": "continuous", "group_indices": {"arm": 6}},
            release_guard={"mode": "latched_release", "kinematics": "yam",
                           "position_tolerance_m": .005},
        ), .01)
        measured = np.array([0., 0., 0., 0., 0., 0., .2])
        target = measured.copy()
        target[1], target[6] = .3, 1.
        state = RobotState({"arm": measured}, 0, 0)
        executor.reset(state)
        reference = ActionHorizon(
            0, 10000000, "release-before-gap", {"arm": np.stack([target, target])},
            tracking_groups={"arm": target},
        )
        command = executor.step(0, state, reference)
        self.assertTrue(executor.has_pending_release)
        held = executor.hold(10000000, RobotState(command.groups, 10000000, 1))
        self.assertTrue(executor.has_pending_release)
        self.assertEqual(held.groups["arm"][6], .2)
        executor.step(20000000, state, reference)
        self.assertEqual(executor.gripper_diagnostics["arm"]["release_plan_id"], "release-before-gap")

    def test_every_chunk_target_is_applied_with_physics_running_during_inference(self):
        for chunk_steps in (30, 32):
            for alignment in ("episode", "plan"):
                with self.subTest(chunk_steps=chunk_steps, alignment=alignment):
                    clock = WallClock()
                    client = RpcClient(clock)
                    worker = DelayedRampWorker(client, clock, chunk_steps)
                    runtime = AsyncSimRuntime(
                        configuration(chunk_steps, alignment), client=client, clock=clock, worker=worker,
                    )
                    run = runtime.run_policy(max_steps=2 * chunk_steps, timeout_s=5)
                    self.assertEqual(len(client.applied), 2 * chunk_steps)
                    self.assertEqual(
                        [command.command_seq for command, _ts in client.applied],
                        [command["command_seq"] for command in client.commands],
                    )
                    for name in client.episode.command_group_dims:
                        np.testing.assert_allclose(
                            [command.groups[name][0] for command, _ts in client.applied],
                            np.concatenate([100 * seq + np.arange(chunk_steps) for seq in (1, 2)]),
                        )
                        np.testing.assert_allclose(
                            [command.groups[name][1] for command, _ts in client.applied],
                            np.tile(np.where(np.arange(chunk_steps) == 1, 0.0, 1.0), 2),
                            atol=1e-12,
                        )
                    for offset in (0, chunk_steps):
                        np.testing.assert_allclose(
                            np.diff([ts for _command, ts in client.applied[offset:offset + chunk_steps]]), .04,
                        )
                    self.assertGreaterEqual(
                        worker.submitted_sim_times[1] + 1e-12,
                        client.commands[0]["issued_sim_ts"] + chunk_steps * .04,
                    )
                    self.assertTrue(all(
                        finished > submitted
                        for submitted, finished in zip(worker.submitted_sim_times, worker.finished_sim_times)
                    ))
                    self.assertGreater(client.physics_ticks, 10 * len(client.applied))
                    self.assertEqual(run["accepted_plans"], 2)
                    self.assertEqual(run["asyncsim_metrics"]["commands"]["expired"], 0)

    def test_real_overruns_are_reported_without_bursting_or_retiming(self):
        clock = WallClock()
        client = RpcClient(clock, health_ticks=28)
        worker = DelayedRampWorker(client, clock, 30)
        run = AsyncSimRuntime(configuration(), client=client, clock=clock, worker=worker).run_policy(
            max_steps=6, timeout_s=5,
        )
        self.assertEqual(len(client.applied), 6)
        np.testing.assert_allclose(
            np.diff([command["issued_sim_ts"] for command in client.commands]), .12,
        )
        np.testing.assert_allclose(
            [command.groups["left_arm"][0] for command, _ts in client.applied],
            100 + 3 * np.arange(6),
        )
        events = run["audit"]["manimux_events"]
        first_command = next(index for index, event in enumerate(events) if event["kind"] == "command_ack")
        skipped = [event for event in events[first_command + 1:]
                   if event["kind"] == "control_periods_skipped"]
        self.assertEqual(len(skipped), 5)
        self.assertTrue(all(event["count"] == 2 for event in skipped))

    def test_stale_snapshot_command_expires_instead_of_refreshing_its_timestamp(self):
        clock = WallClock()
        client = RpcClient(clock)
        runtime = AsyncSimRuntime(configuration(), client=client, clock=clock)
        runtime.start()
        try:
            observation = runtime.observe()
            client.advance(51)
            with self.assertRaises(AsyncSimCommandRejected) as caught:
                runtime.execute(observation)
            self.assertEqual(caught.exception.reason, "expired")
            self.assertFalse(client.applied)
        finally:
            runtime.close()


if __name__ == "__main__":
    unittest.main()
