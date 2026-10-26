"""Native action rows are indivisible; only not-yet-started rows are replaceable."""
from copy import deepcopy
from dataclasses import replace
import unittest

import numpy as np

from async_runtime.adapters.canonical_joint_mapper import CanonicalJointMapper
from async_runtime.adapters.native_eef import NativeEEFActionAdapter, NativeJointActionAdapter
from async_runtime.episode import AsyncEpisodeRuntime, EpisodeState
from tests.native_control_fixture import native_fixture
from async_runtime.canonical_command import CanonicalCommand


class AtomicNativeActionTests(unittest.TestCase):
    def fixture(self, cls):
        Env, MetaControl = native_fixture()
        env = Env()
        adapter = cls(env, canonical_mapper=CanonicalJointMapper(env.robot_manager),
                      meta_control_factory=MetaControl)
        runtime = AsyncEpisodeRuntime()
        adapter.bind(runtime)
        runtime.reset(episode_id="e")
        return env, adapter, runtime

    def command(self, cls, seq=1, expires=10.):
        command = CanonicalCommand("e", seq, 0., 0., expires, "p", "eef_pose", {
            "left_arm": (.1, .2, .3, 1., 0., 0., 0., .5),
            "right_arm": (.2, .3, .4, 1., 0., 0., 0., .8),
        })
        groups = command.groups if cls is NativeEEFActionAdapter else {
            "left_arm": [.1] * 6 + [.5], "right_arm": [.2] * 6 + [.8]}
        return replace(command, action_space=cls.action_space, groups=groups,
                       expires_at_sim_ts=expires)

    def test_arrivals_at_every_interpolation_tick_preserve_native_sequences(self):
        for cls in (NativeEEFActionAdapter, NativeJointActionAdapter):
            for offset in range(1, 10):
                with self.subTest(space=cls.action_space, arrival_tick=offset):
                    env, adapter, runtime = self.fixture(cls)
                    first = self.command(cls)
                    groups = {k: [v[0] + .4, *v[1:]] for k, v in first.groups.items()}
                    second = replace(first, command_seq=2, groups=groups)
                    self.assertTrue(runtime.submit_command(first)["accepted"])
                    for _ in range(offset):
                        runtime.tick()
                    self.assertTrue(runtime.submit_command(second)["accepted"])
                    ik_before = env.ik_calls
                    for _ in range(10 - offset):
                        runtime.tick()
                    self.assertEqual(len(adapter.records), 1)
                    self.assertEqual(env.ik_calls, ik_before, "no planning until the active action finishes")
                    for _ in range(10):
                        runtime.tick()
                    Env, _ = native_fixture()
                    reference = Env()
                    reference.take_action(deepcopy(adapter.native_action(first)))
                    reference.take_action(deepcopy(adapter.native_action(second)))
                    self.assertEqual(len(env.targets), 20)
                    for actual, expected in zip(env.targets, reference.targets, strict=True):
                        for key in expected:
                            np.testing.assert_array_equal(actual[key]["position"], expected[key]["position"])
                    self.assertEqual([r["start_physics_step"] for r in adapter.records], [0, 10])
                    self.assertEqual([r["executed_interpolation_ticks"] for r in adapter.records], [10, 10])
                    self.assertEqual(adapter.audit()["discarded_pending_ticks"], 0)

    def test_busy_commands_stay_latest_pending_not_fifo(self):
        for cls in (NativeEEFActionAdapter, NativeJointActionAdapter):
            env, adapter, runtime = self.fixture(cls)
            runtime.submit_command(self.command(cls))
            runtime.tick()
            runtime.submit_command(self.command(cls, 2))
            runtime.tick()
            runtime.submit_command(self.command(cls, 3))
            for _ in range(9):
                runtime.tick()
            self.assertEqual([r["command_seq"] for r in adapter.records], [1, 3])
            self.assertEqual(env.sim._sim_step_counter, 11)

    def test_active_expiry_cannot_cut_off_interpolation(self):
        for cls in (NativeEEFActionAdapter, NativeJointActionAdapter):
            _, adapter, runtime = self.fixture(cls)
            runtime.submit_command(self.command(cls, expires=.012))
            for _ in range(10):
                runtime.tick()
            self.assertEqual(adapter.native_ticks, 10)
            self.assertEqual(runtime.state, EpisodeState.RUNNING)
            runtime.tick()
            self.assertEqual(runtime.state, EpisodeState.SAFE_HOLD)
            self.assertTrue(adapter.ready_for_command())

    def test_expired_waiting_action_is_not_started(self):
        for cls in (NativeEEFActionAdapter, NativeJointActionAdapter):
            _, adapter, runtime = self.fixture(cls)
            runtime.submit_command(self.command(cls))
            runtime.tick()
            runtime.submit_command(self.command(cls, 2, expires=.012))
            for _ in range(10):
                runtime.tick()
            self.assertEqual([r["command_seq"] for r in adapter.records], [1])
            self.assertEqual(adapter.native_ticks, 10)

    def test_reset_and_explicit_safe_hold_cancel_for_safety(self):
        for cls in (NativeEEFActionAdapter, NativeJointActionAdapter):
            _, adapter, runtime = self.fixture(cls)
            runtime.submit_command(self.command(cls))
            runtime.tick()
            with self.assertRaisesRegex(RuntimeError, "active native interpolation"):
                adapter.apply_command(self.command(cls, 2))
            runtime.safe_hold()
            self.assertTrue(adapter.ready_for_command())
            runtime.reset(episode_id="next")
            self.assertEqual(adapter.records, [])
            self.assertEqual(runtime.command_buffer.pending, [])

    def test_default_runtime_command_replacement_is_unchanged(self):
        applied = []
        runtime = AsyncEpisodeRuntime()
        runtime.set_command_handlers({"left_arm": 7, "right_arm": 7}, applied.append)
        runtime.reset(episode_id="e")
        runtime.submit_command(self.command(NativeJointActionAdapter))
        runtime.tick()
        runtime.submit_command(self.command(NativeJointActionAdapter, 2))
        runtime.tick()
        self.assertEqual([c.command_seq for c in applied], [1, 2])


if __name__ == "__main__":
    unittest.main()
