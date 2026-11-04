"""Pi05 keeps joint actions; only the native control implementation interpolates."""
from copy import deepcopy
from dataclasses import replace
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from async_runtime.adapters.canonical_joint_mapper import CanonicalJointMapper
from async_runtime.adapters.native_eef import NativeJointActionAdapter
from tests.test_native_eef_ablation import native_fixture, NativeEEFTests
from async_benchmark.profile_loader import load_profile
from async_benchmark.robodojo_runtime import build_robodojo_runtime
from manimux.policies.xpolicylab.codec import GroupLayout, encode_observation
from manimux.types import ObservationSnapshot, RobotState


class NativeJointTests(unittest.TestCase):
    def test_periodic_and_fresh_streams_deliver_native_gripper_to_model(self):
        Env, MetaControl = native_fixture()
        env = Env()
        observations = {0: {"state": {
            "left_arm_joint_state": [.1] * 6, "left_ee_joint_state": [1.],
            "right_arm_joint_state": [.2] * 6, "right_ee_joint_state": [.4],
        }, "vision": {}}}
        env.obs_manager.collect_freq = 25
        env.obs_manager.render_for_capture = lambda: None
        env.obs_manager.get_obs = lambda **kwargs: deepcopy(observations)
        env.robot_manager.get_end_effector_real_val = Mock(side_effect=AssertionError("physical read"))
        root = Path(__file__).resolve().parents[1]
        profile = load_profile(root / "async_config/profiles/manimux_pi05_zero_delay.yml")
        bundle = build_robodojo_runtime(env, profile, meta_control_factory=MetaControl,
                                       control_chain="native_joint")
        stream = "proprio.canonical_joint_state"
        periodic = bundle.sensors.capture(stream, .004)
        fresh = bundle.sensors.capture_policy_snapshot((stream,), .004)[stream]
        self.assertEqual(periodic, fresh)
        for payload in (periodic, fresh):
            snapshot = ObservationSnapshot(RobotState(
                {name: np.asarray(values) for name, values in payload[0].items()}, 0, 1), {})
            wire = encode_observation(snapshot,
                layouts=[GroupLayout(f"{side}_arm", side, 6, 1) for side in ("left", "right")],
                camera_map={}, instruction="test", frequency=25)
            for side in ("left", "right"):
                key = f"{side}_ee_joint_state"
                np.testing.assert_array_equal(wire["state"][key],
                                              np.asarray(observations[0]["state"][key], dtype=np.float32))
        env.robot_manager.get_end_effector_real_val.assert_not_called()

    def fixture(self):
        Env, MetaControl = native_fixture()
        env = Env()
        adapter = NativeJointActionAdapter(env, canonical_mapper=CanonicalJointMapper(env.robot_manager),
                                         meta_control_factory=MetaControl)
        return env, adapter

    def test_state_uses_native_normalized_target_not_measured_opening(self):
        env, adapter = self.fixture()
        env.robot_manager.get_end_effector_real_val = Mock(side_effect=AssertionError("physical read"))
        observations = {0: {"state": {
            "left_arm_joint_state": [.1] * 6, "left_ee_joint_state": [1.],
            "right_arm_joint_state": [.2] * 6, "right_ee_joint_state": [.4],
        }}}
        original = deepcopy(observations)
        state = adapter.state_payload(observations)
        self.assertEqual(state, {0: {"left_arm": [.1] * 6 + [1.], "right_arm": [.2] * 6 + [.4]}})
        self.assertEqual(observations, original)
        env.robot_manager.get_end_effector_real_val.assert_not_called()
        self.assertEqual(adapter.audit()["gripper_state_source"],
                         "robodojo_observation_normalized_prev_control")

    def test_state_matches_real_obs_manager_for_both_gripper_signs(self):
        path = Path(__file__).resolve().parents[1] / "RoboDojo/env/observation_manager/obs_manager.py"
        tree = ast.parse(path.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ObsManager")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "get_obs")
        namespace = {"deepcopy": deepcopy}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
        for sign in (1, -1):
            with self.subTest(sign=sign):
                env, adapter = self.fixture()
                manager = env.robot_manager
                for robot in manager.robot_list:
                    robot.gripper_scale = (.01, .05)
                    robot.gripper_move["sign"] = sign
                    manager.control_manager.prev_control[0][robot.gripper_name + "_joint_state"] = {
                        "position": [.05, .05]}
                manager.get_end_effector_real_val = lambda robot, env_idx_list: {0: [.022, .022]}
                observer = SimpleNamespace(num_envs=1, instruction=["test"], collect_freq=25,
                    camera_manager=None, capture_manager=None, robot_manager=manager,
                    robot_cfg={"joint_states": True, "world_ee_state": False})
                observation = namespace["get_obs"](observer)
                measured = adapter.canonical_mapper.state_payload(observation)
                fixed = adapter.state_payload(observation)
                for side in ("left", "right"):
                    expected = observation[0]["state"][f"{side}_ee_joint_state"][0]
                    self.assertEqual(fixed[0][f"{side}_arm"][-1], expected)
                    self.assertAlmostEqual(expected, 1. if sign == 1 else 0.)
                    self.assertAlmostEqual(measured[0][f"{side}_arm"][-1], .3 if sign == 1 else .7)

    def test_state_requires_valid_native_gripper_without_measured_fallback(self):
        _, adapter = self.fixture()
        observation = {0: {"state": {
            "left_arm_joint_state": [.1] * 6, "left_ee_joint_state": [1.],
            "right_arm_joint_state": [.2] * 6, "right_ee_joint_state": [.4],
        }}}
        for value in ([], [float("nan")], [float("inf")], [.1, .2]):
            with self.subTest(value=value):
                invalid = deepcopy(observation)
                invalid[0]["state"]["left_ee_joint_state"] = value
                with self.assertRaisesRegex(ValueError, "invalid native joint state"):
                    adapter.state_payload(invalid)
        del observation[0]["state"]["left_ee_joint_state"]
        with self.assertRaises(KeyError):
            adapter.state_payload(observation)

    def test_exact_native_joint_sequence_without_ik(self):
        Env, MetaControl = native_fixture()
        reference, env = Env(), Env()
        adapter = NativeJointActionAdapter(env, canonical_mapper=CanonicalJointMapper(env.robot_manager),
                                         meta_control_factory=MetaControl)
        command = replace(NativeEEFTests().command(), action_space="joint_position", groups={
            "left_arm": [.1, .2, .3, .4, .5, .6, .7],
            "right_arm": [-.1, -.2, -.3, -.4, -.5, -.6, .8],
        })
        action = adapter.native_action(command)
        reference.take_action(deepcopy(action))
        adapter.apply_command(command)
        self.assertEqual(env.sim._sim_step_counter, 0)
        for tick in range(10):
            adapter.advance(tick * .004, .004)
        for actual, expected in zip(env.targets, reference.targets, strict=True):
            for key in expected:
                np.testing.assert_array_equal(actual[key]["position"], expected[key]["position"])
        self.assertEqual(env.ik_calls, 0)
        self.assertEqual(reference.ik_calls, 0)
        self.assertEqual(adapter.audit()["action_space"], "joint_position")
        self.assertEqual(adapter.group_dims, {"left_arm": 7, "right_arm": 7})

    def test_eef_command_rejected(self):
        Env, MetaControl = native_fixture()
        env = Env()
        adapter = NativeJointActionAdapter(env, canonical_mapper=CanonicalJointMapper(env.robot_manager),
                                         meta_control_factory=MetaControl)
        with self.assertRaisesRegex(ValueError, "contract mismatch"):
            adapter.apply_command(NativeEEFTests().command())
