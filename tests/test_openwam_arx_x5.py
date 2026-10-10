"""Exercise the official OpenWAM recipe, visible observations and X5 IK boundary."""

from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manimux"))

from manimux.cli import load_config  # noqa: E402
from manimux.kinematics.poses import matrix_pose, pose_matrix  # noqa: E402
from manimux.policies.xpolicylab.codec import (  # noqa: E402
    GroupLayout,
    decode_policy_actions,
    encode_observation,
)
from manimux.policy_adapter import build_policy_adapter  # noqa: E402
from manimux.servers.asyncsim_openwam import resolve_server  # noqa: E402
from manimux.types import (  # noqa: E402
    ActionContext,
    InferenceRequest,
    ObservationSnapshot,
    RobotState,
    SensorFrame,
)

from async_benchmark import load_profile  # noqa: E402
from async_benchmark.manimux_runtime_executor import AsyncSimRuntimeBenchmarkExecutor  # noqa: E402

EXPERIMENT = ROOT / "manimux/manimux/configs/experiments/asyncsim/robodojo_openwam_insert_key.yaml"
LOCAL = ROOT / "manimux/manimux/configs/local/asyncsim_openwam.example.yaml"
PROFILE = ROOT / "async_config/profiles/manimux_openwam_zero_delay.yml"


@unittest.skipUnless(find_spec("mink") and find_spec("quadprog"), "X5 IK dependencies required")
class OpenWAMX5Tests(unittest.TestCase):
    def setUp(self):
        self.config = load_config(EXPERIMENT, local=LOCAL)
        self.adapter = build_policy_adapter(self.config["robot"], self.config["policy"])
        self.joints = {
            "left_arm": np.array([0.2, 0.8, -0.7, 0.4, 0.6, -0.2, 0.4]),
            "right_arm": np.array([-0.3, 0.7, -0.8, 0.2, -0.4, 0.3, 0.6]),
        }
        self.layouts = [GroupLayout(name, name.removesuffix("_arm"), 6, 1) for name in self.joints]

    def world_pose(self, name, joints):
        base = pose_matrix(self.config["policy"]["adapter"]["base_poses"][name])
        return matrix_pose(base @ self.adapter.kinematics.models[name].fk(joints))

    def observation(self):
        pose_state = {
            f"{name.removesuffix('_arm')}_ee_pose": self.world_pose(name, q) for name, q in self.joints.items()
        }
        control = {"left_ee_joint_state": [0.2], "right_ee_joint_state": [0.3]}
        packets = {
            stream: {"episode_id": "test", "seq": 1, "capture_ts": 0.1, "available_ts": 0.1, "payload": {0: state}}
            for stream, state in (("proprio.ee_pose", pose_state), ("proprio.joint_state", control))
        }
        frames = {
            name: SensorFrame(name, np.full((2, 3, 3), index, dtype=np.uint8), 100, 1)
            for index, name in enumerate(("head", "left_wrist", "right_wrist"))
        }
        return ObservationSnapshot(RobotState(deepcopy(self.joints), 100, 1), frames, packets)

    def request(self, seq=1, session="test"):
        observation = self.adapter.build_observation(self.observation())
        return self.adapter.prepare_request(InferenceRequest(session, seq, 100, 10**10, observation, "insert the key"))

    def wire_actions(self, *, unreachable=False):
        steps = []
        for index in range(32):
            step = {}
            for name, initial in self.joints.items():
                q = initial.copy()
                q[:6] += 0.001 * index
                prefix = name.removesuffix("_arm")
                step[f"{prefix}_ee_pose"] = self.world_pose(name, q)
                step[f"{prefix}_ee_joint_state"] = [0.25 if prefix == "left" else 0.75]
            steps.append(step)
        if unreachable:
            steps[5]["left_ee_pose"][:3] = [5, 5, 5]
        return steps

    def decode(self, steps, seq=1):
        raw = decode_policy_actions(steps, layouts=self.layouts, format="pose")
        return self.adapter.decode_action(raw, ActionContext(seq, 100, 200))

    def test_recipe_preserves_official_identity_and_plain_chunk_schedule(self):
        identity = self.config["policy"]["expected_backend"]["model"]
        self.assertEqual(identity["policy_name"], "OpenWAM")
        self.assertEqual(identity["checkpoint_source"], "huggingface:OpenWAM/OpenWAM-Alpha-Sim-RoboDojo")
        self.assertEqual(identity["checkpoint_variant"], "2c1302294e3ba8319bbdb2c803b7a27de9292d03")
        self.assertEqual(identity["action_horizon"], 32)
        self.assertEqual(self.config["inference"]["inference_schedule"], "serial")
        self.assertEqual(self.config["inference"]["algorithm"], "manimux")
        executor = AsyncSimRuntimeBenchmarkExecutor(EXPERIMENT, local=LOCAL)
        executor.validate_profile("insert_key", load_profile(PROFILE).streams)
        with self.assertRaisesRegex(ValueError, "lacks"):
            executor.validate_profile("insert_key", {"proprio.canonical_joint_state": {}})

    def test_visible_pose_and_control_gripper_reach_real_wire_encoding(self):
        original = self.observation()
        policy_view = self.adapter.build_observation(original)
        request = self.adapter.prepare_request(InferenceRequest("test", 1, 100, 10**10, policy_view))
        wire = encode_observation(
            policy_view,
            layouts=self.layouts,
            camera_map=self.config["policy"]["adapter"]["camera_map"],
            instruction="insert the key",
            frequency=25,
        )
        wire["state"].update(request.model_state)
        np.testing.assert_allclose(wire["state"]["left_ee_joint_state"], [0.2])
        np.testing.assert_allclose(wire["state"]["right_ee_joint_state"], [0.3])
        for name, q in self.joints.items():
            key = f"{name.removesuffix('_arm')}_ee_pose"
            np.testing.assert_allclose(wire["state"][key], self.world_pose(name, q))
        self.assertEqual(original.state.groups["left_arm"][-1], 0.4)
        self.assertIs(policy_view.stream_packets, original.stream_packets)
        self.assertEqual(policy_view.state.monotonic_ns, original.state.monotonic_ns)
        np.testing.assert_array_equal(wire["vision"]["cam_right_wrist"]["color"], original.frames["right_wrist"].data)

    def test_absolute_pose_round_trip_has_no_delta_reframe_or_tool_offset(self):
        self.request()
        steps = self.wire_actions()
        chunk = self.decode(steps)
        self.assertEqual(chunk.horizon_steps, 32)
        self.assertEqual(chunk.dt_ns, 40_000_000)
        for name in self.joints:
            prefix = name.removesuffix("_arm")
            for q, step in zip(chunk.groups[name], steps):
                np.testing.assert_allclose(
                    pose_matrix(self.world_pose(name, q)), pose_matrix(step[f"{prefix}_ee_pose"]), atol=1e-4
                )
                self.assertEqual(q[-1], step[f"{prefix}_ee_joint_state"][0])

    def test_reset_invalidates_previous_observation_anchor(self):
        self.request()
        self.request(seq=2, session="next")
        with self.assertRaisesRegex(ValueError, "matching observation anchor"):
            self.decode(self.wire_actions())
        self.assertEqual(self.decode(self.wire_actions(), seq=2).horizon_steps, 32)

    def test_entire_chunk_is_rejected_on_ik_failure_then_recovers(self):
        self.request()
        with self.assertRaisesRegex(ValueError, "IK rejected"):
            self.decode(self.wire_actions(unreachable=True))
        self.request(seq=2)
        self.assertEqual(self.decode(self.wire_actions(), seq=2).horizon_steps, 32)

    def test_short_horizon_and_invalid_quaternion_are_rejected(self):
        self.request()
        with self.assertRaisesRegex(ValueError, "horizon"):
            self.decode(self.wire_actions()[:1])
        self.request(seq=2)
        steps = self.wire_actions()
        steps[0]["right_ee_pose"][3:] = 0
        with self.assertRaisesRegex(ValueError, "quaternion"):
            self.decode(steps, seq=2)

    def test_missing_visible_pose_or_gripper_does_not_fall_back(self):
        for stream in ("proprio.ee_pose", "proprio.joint_state"):
            observation = self.observation()
            del observation.stream_packets[stream]
            with self.assertRaisesRegex(ValueError, stream):
                self.adapter.build_observation(observation)

    def test_configuration_rejects_wrong_model_or_pose_frame(self):
        for section, key, value in (
            ("adapter", "action_semantics", "relative_pose"),
            ("options", "action_format", "native"),
        ):
            policy = deepcopy(self.config["policy"])
            policy[section][key] = value
            with self.assertRaises(ValueError):
                build_policy_adapter(self.config["robot"], policy)
        policy = deepcopy(self.config["policy"])
        policy["expected_backend"]["model"]["policy_name"] = "Xiaomi_Robotics_1"
        with self.assertRaisesRegex(ValueError, "identity"):
            build_policy_adapter(self.config["robot"], policy)

    @unittest.skipUnless(
        (
            ROOT / "manimux/checkpoints/finetuned/openwam_huggingface/OpenWAM-Alpha-Sim-RoboDojo/download-manifest.json"
        ).is_file(),
        "Official assets not downloaded",
    )
    def test_actual_launcher_resolves_selected_official_checkpoint(self):
        server = resolve_server(EXPERIMENT, LOCAL, verify_weights=False)
        self.assertEqual(server["policy_name"], "OpenWAM")
        self.assertFalse(server["allow_dummy_policy"])
        self.assertEqual(server["ckpt_dir"], server["model_dir"])


if __name__ == "__main__":
    unittest.main()
