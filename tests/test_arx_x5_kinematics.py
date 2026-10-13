"""通过公开模型接口验证 X5 的运动学、限位和失败语义。"""

from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manimux"))

from manimux.embodiments.arm.arx_x5 import RoboDojoX5Arm, ArxX5Kinematics  # noqa: E402
from manimux.embodiments.robot.base import RobotModel  # noqa: E402


@unittest.skipUnless(find_spec("mink") and find_spec("quadprog"), "需要 manimux[arx-x5-ik] 可选依赖")
class ArxX5KinematicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot = RobotModel.from_config(
            ROOT / "manimux/manimux/configs/embodiment/robot/robodojo_x5_dual.yaml"
        )

    def setUp(self):
        self.model = self.robot.kinematics.models["left_arm"]

    def assert_pose_close(self, actual, expected):
        self.assertLessEqual(np.linalg.norm(actual[:3, 3] - expected[:3, 3]), 1e-5)
        error = Rotation.from_matrix(actual[:3, :3].T @ expected[:3, :3]).magnitude()
        self.assertLessEqual(error, 1e-4)

    def test_public_assembly_layout_and_zero_pose(self):
        self.assertEqual(tuple(self.robot.groups), ("left_arm", "right_arm"))
        for model in self.robot.kinematics.models.values():
            self.assertEqual(model.num_coordinates, 7)
            self.assertEqual((model.base_frame, model.tcp_frame), ("base_link", "link6"))
            np.testing.assert_allclose(model.fk(np.zeros(7))[:3, 3], [.0977, -.0005, .1565], atol=5e-7)
            np.testing.assert_allclose(model.fk(np.zeros(7))[:3, :3], np.eye(3), atol=1e-12)
        self.assertEqual(self.robot.action_layouts["left_arm"], {"arm_dofs": 6, "gripper_dofs": 1})

    def test_offline_provider_cannot_be_used_as_hardware(self):
        with self.assertRaises(TypeError):
            RoboDojoX5Arm()

    def test_gripper_mapping_and_pose_independence(self):
        q = np.array([.4, .8, -.9, .2, .5, -.3, 0.])
        reference = self.model.fk(q)
        for opening, physical in ((0., -.01), (.5, .017), (1., .044)):
            q[-1] = opening
            np.testing.assert_allclose(self.model.fk(q), reference)
            np.testing.assert_allclose(self.model.visual_configuration(q)[-2:], physical, atol=1e-15)

    def test_reachable_poses_from_perturbed_seed(self):
        rng = np.random.default_rng(23)
        for _ in range(24):
            target_q = np.r_[rng.uniform(-1.2, 1.2, 6), rng.uniform(0, 1)]
            target = self.model.fk(target_q)
            seed = target_q.copy()
            seed[:6] += rng.uniform(-.04, .04, 6)
            result = self.model.ik(target, seed, fixed_coordinates={"gripper": .25})
            self.assertTrue(result.converged, result.reason)
            self.assertEqual(result.joints[-1], .25)
            self.assert_pose_close(self.model.fk(result.joints), target)

    def test_continuous_trajectory_stays_on_seed_branch(self):
        seed = np.array([.2, .8, -.7, .4, .6, -.2, .5])
        initial = seed.copy()
        for phase in np.linspace(0, 2 * np.pi, 65):
            q = initial.copy()
            q[:6] += .035 * np.sin(phase + np.arange(6))
            target = self.model.fk(q)
            result = self.model.ik(target, seed, fixed_coordinates={"gripper": .5})
            self.assertTrue(result.converged, result.reason)
            self.assertLess(np.max(np.abs(result.joints[:6] - seed[:6])), .1)
            self.assert_pose_close(self.model.fk(result.joints), target)
            seed = result.joints.copy()

    def test_limits_near_stops_and_outside_seed(self):
        lower, upper = self.model.joint_position_limits()
        np.testing.assert_allclose(lower, [-10.] * 5 + [-3.14])
        np.testing.assert_allclose(upper, [10.] * 5 + [3.14])
        for bound, sign in ((lower, 1), (upper, -1)):
            q = np.r_[bound + sign * .02, .5]
            seed = np.r_[bound + sign * .025, .5]
            result = self.model.ik(self.model.fk(q), seed, fixed_coordinates={"gripper": .5})
            self.assertTrue(result.converged, result.reason)
            self.assertTrue(np.all(result.joints[:6] >= lower))
            self.assertTrue(np.all(result.joints[:6] <= upper))
            self.assert_pose_close(self.model.fk(result.joints), self.model.fk(q))
        bad = np.zeros(7)
        bad[0] = 10.1
        result = self.model.ik(np.eye(4), bad, fixed_coordinates={"gripper": .5})
        self.assertFalse(result.converged)
        self.assertEqual(result.reason, "seed_outside_joint_limits")
        self.assertIsNone(result.joints)

    def test_unreachable_goal_is_rejected_without_candidate(self):
        target = np.eye(4)
        target[:3, 3] = [5, -5, 5]
        result = self.model.ik(target, np.zeros(7), fixed_coordinates={"gripper": 0.})
        self.assertFalse(result.converged)
        self.assertIsNone(result.joints)
        q = np.array([.1, .7, -.6, .2, .5, -.2, .5])
        recovery = self.model.ik(self.model.fk(q), q, fixed_coordinates={"gripper": .5})
        self.assertTrue(recovery.converged)

    def test_budget_exhaustion_returns_failure(self):
        model = ArxX5Kinematics(max_iterations=1)
        q = np.array([.4, .8, -.5, .3, .9, -.4, .5])
        result = model.ik(model.fk(q), np.zeros(7), fixed_coordinates={"gripper": .5})
        self.assertFalse(result.converged)
        self.assertEqual(result.reason, "iteration_limit")
        self.assertIsNone(result.joints)

    def test_fixed_coordinate_contract(self):
        for fixed in ({}, {"joint1": 0., "gripper": .5}):
            with self.assertRaises(NotImplementedError):
                self.model.ik(np.eye(4), np.zeros(7), fixed_coordinates=fixed)
        for fixed in ({"unknown": 0}, {"gripper": 1.01}, {"gripper": float("nan")}, {"gripper": [.5]}):
            with self.assertRaises(ValueError):
                self.model.ik(np.eye(4), np.zeros(7), fixed_coordinates=fixed)

    def test_invalid_input_is_rejected(self):
        for q in (np.zeros(6), np.zeros((7, 1)), [float("nan")] * 7, [0.] * 6 + [1.1]):
            with self.assertRaises(ValueError):
                self.model.fk(q)
        target = np.eye(4)
        target[0, 0] = -1
        with self.assertRaises(ValueError):
            self.model.ik(target, np.zeros(7), fixed_coordinates={"gripper": .5})


if __name__ == "__main__":
    unittest.main()
