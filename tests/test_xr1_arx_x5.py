"""验证 XR1 的观测锚点、MiBot 轴变换与 X5 关节解码合同。"""

from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manimux"))

from manimux.cli import load_config  # noqa: E402
from manimux.policy_adapter import build_policy_adapter  # noqa: E402
from manimux.policies.xpolicylab.codec import GroupLayout, encode_observation  # noqa: E402
from manimux.runtime.rtc.request import RtcInferenceRequest  # noqa: E402
from manimux.types import ActionContext, InferenceRequest, ObservationSnapshot, RobotState, SensorFrame  # noqa: E402


@unittest.skipUnless(find_spec("mink") and find_spec("quadprog"), "需要 X5 IK 依赖")
class XR1X5Tests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(
            ROOT / "manimux/manimux/configs/experiments/asyncsim/robodojo_xr1_insert_key.yaml",
            local=ROOT / "manimux/manimux/configs/local/asyncsim_xr1.example.yaml",
        )
        self.adapter = build_policy_adapter(self.config["robot"], self.config["policy"])
        self.adapter.validate(self.config["robot"], self.config["policy"])
        self.anchor = {
            "left_arm": np.array([.2, .8, -.7, .4, .6, -.2, .4]),
            "right_arm": np.array([-.3, .7, -.8, .2, -.4, .3, .6]),
        }

    def observation(self, *, openings=None):
        openings = openings or {name: q[-1] for name, q in self.anchor.items()}
        frames = {name: SensorFrame(name, np.zeros((2, 3, 3), dtype=np.uint8), 100, 1)
                  for name in ("head", "left_wrist", "right_wrist")}
        packet = {"episode_id": "test", "seq": 1, "capture_ts": .1, "available_ts": .1,
                  "payload": {0: {name.replace("_arm", "_ee") + "_joint_state": [opening]
                                  for name, opening in openings.items()}}}
        return ObservationSnapshot(RobotState(self.anchor, 100, 1), frames,
                                   {"proprio.joint_state": packet})

    def request(self, seq=1, session="test"):
        obs = self.adapter.build_observation(self.observation())
        request = InferenceRequest(session, seq, 100, 10**10, obs, "insert the key")
        self.adapter.prepare_request(request)
        return ActionContext(seq, 100, 200)

    def test_policy_and_delta_anchor_use_applied_gripper_target(self):
        measured = self.observation(openings={"left_arm": .2, "right_arm": .3})
        policy_view = self.adapter.build_observation(measured)
        self.assertEqual(measured.state.groups["left_arm"][-1], .4)
        self.assertEqual(measured.state.groups["right_arm"][-1], .6)
        self.assertEqual(policy_view.state.groups["left_arm"][-1], .2)
        self.assertEqual(policy_view.state.groups["right_arm"][-1], .3)
        wire = encode_observation(
            policy_view, layouts=[GroupLayout(name, name.split("_")[0], 6, 1) for name in self.anchor],
            camera_map=self.config["policy"]["adapter"]["camera_map"], instruction="insert tubes", frequency=25,
        )
        np.testing.assert_allclose(wire["state"]["left_ee_joint_state"], [.2])
        np.testing.assert_allclose(wire["state"]["right_ee_joint_state"], [.3])
        np.testing.assert_array_equal(policy_view.state.groups["left_arm"][:6], self.anchor["left_arm"][:6])
        request = InferenceRequest("test", 1, 100, 10**10, policy_view)
        self.adapter.prepare_request(request)
        actions = np.zeros((3, 60))
        actions[:, 6] = .05
        actions[:, 14] = -.1
        chunk = self.adapter.decode_action(actions, ActionContext(1, 100, 200))
        np.testing.assert_allclose(chunk.groups["left_arm"][:, -1], [.25] * 3)
        np.testing.assert_allclose(chunk.groups["right_arm"][:, -1], [.2] * 3)
        self.assertIs(policy_view.stream_packets, measured.stream_packets)

    def test_missing_control_observation_fails_explicitly(self):
        obs = self.observation()
        obs.stream_packets.clear()
        with self.assertRaisesRegex(ValueError, "gripper control state"):
            self.adapter.build_observation(obs)

    def test_configuration_pins_huggingface_layout(self):
        self.assertEqual(self.config["policy"]["horizon_policy_steps"], 30)
        identity = self.config["policy"]["expected_backend"]["model"]
        self.assertEqual(identity["checkpoint_source"], "huggingface:RoboDojo-Benchmark/RoboDojo")
        self.assertEqual(identity["action_horizon"], 30)
        self.assertEqual(self.config["policy"]["action_dt_s"], .04)

    def test_nonzero_deltas_use_mibot_axes_and_original_anchor(self):
        context = self.request()
        original = {k: v.copy() for k, v in self.anchor.items()}
        self.anchor["left_arm"][:] += .1
        actions = np.zeros((2, 60))
        actions[:, :3] = [.001, -.002, .001]
        actions[:, 3:6] = [.002, .001, -.003]
        actions[:, 8:11] = [-.001, .001, .002]
        actions[:, 11:14] = [-.002, .001, .002]
        actions[:, 6], actions[:, 14] = .2, -.2
        chunk = self.adapter.decode_action(actions, context)
        p = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
        for name, offset, opening in (("left_arm", 0, .6), ("right_arm", 8, .4)):
            model = self.adapter.kinematics.models[name]
            pose = model.fk(original[name])
            expected = pose.copy()
            expected[:3, 3] += pose[:3, :3] @ p @ actions[0, offset:offset + 3]
            expected[:3, :3] = (pose[:3, :3] @ p
                @ Rotation.from_rotvec(actions[0, offset + 3:offset + 6]).as_matrix() @ p.T)
            for q in chunk.groups[name]:
                actual = model.fk(q)
                self.assertLess(np.linalg.norm(actual[:3, 3] - expected[:3, 3]), 1e-5)
                self.assertLess(Rotation.from_matrix(actual[:3, :3].T @ expected[:3, :3]).magnitude(), 1e-4)
                self.assertAlmostEqual(q[-1], opening)
        self.assertEqual(chunk.dt_ns, 40_000_000)

    def test_gripper_clipping_preserves_joint_pose(self):
        context = self.request()
        actions = np.zeros((1, 60))
        actions[0, 6], actions[0, 14] = -5, 5
        chunk = self.adapter.decode_action(actions, context)
        self.assertEqual(chunk.groups["left_arm"][0, -1], 0)
        self.assertEqual(chunk.groups["right_arm"][0, -1], 1)
        np.testing.assert_allclose(chunk.groups["left_arm"][0, :6], self.anchor["left_arm"][:6])

    def test_rtc_condition_round_trip_preserves_thirty_joint_targets(self):
        targets = np.tile(np.concatenate(list(self.anchor.values())), (30, 1))
        targets[:, 0] += np.linspace(0, .01, 30)
        targets[:, 7] -= np.linspace(0, .01, 30)
        targets[:, 6] += .1
        targets[:, 13] -= .1
        request = RtcInferenceRequest(
            "rtc-test", 1, 100, 10**10,
            self.adapter.build_observation(self.observation()), "insert the key",
            action_condition=targets, condition_weights=np.ones(30),
        )
        prepared = self.adapter.prepare_request(request)
        self.assertEqual(prepared.action_condition.shape, (30, 60))
        chunk = self.adapter.decode_action(prepared.action_condition, ActionContext(1, 100, 200))
        for name, offset in (("left_arm", 0), ("right_arm", 7)):
            model = self.adapter.kinematics.models[name]
            for actual, target in zip(chunk.groups[name], targets[:, offset:offset + 7]):
                np.testing.assert_allclose(model.fk(actual), model.fk(target), atol=1e-4)
                self.assertAlmostEqual(actual[-1], target[-1])

    def test_failed_chunk_rejects_and_next_request_recovers(self):
        context = self.request()
        actions = np.zeros((2, 60))
        actions[1, 0] = 5
        with self.assertRaisesRegex(ValueError, "IK rejected"):
            self.adapter.decode_action(actions, context)
        chunk = self.adapter.decode_action(np.zeros((1, 60)), self.request(seq=2))
        self.assertEqual(chunk.horizon_steps, 1)

    def test_stale_or_malformed_reply_is_rejected(self):
        context = self.request()
        self.request(seq=2, session="new")
        with self.assertRaisesRegex(ValueError, "no observation anchor"):
            self.adapter.decode_action(np.zeros((1, 60)), context)
        with self.assertRaisesRegex(ValueError, "finite"):
            self.adapter.decode_action(np.full((1, 60), np.nan), ActionContext(2, 100, 200))


if __name__ == "__main__":
    unittest.main()
