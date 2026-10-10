from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from async_benchmark.robodojo_runtime import build_robodojo_runtime
from async_benchmark.profile_loader import load_profile
from async_runtime.adapters import ActionAdapter, CanonicalJointMapper
from async_runtime.canonical_command import CanonicalCommand
from async_runtime.clock import DeterministicClock
from async_runtime.episode import AsyncEpisodeRuntime, EpisodeState
from tests.test_robodojo_adapters import FakeControlEnv, FakeMetaControl, FakeRewardManager


def make_env() -> FakeControlEnv:
    env = FakeControlEnv()
    robots = [
        SimpleNamespace(
            type="target", robot_type="arm", arm_name=f"{side}_arm",
            gripper_name=f"{side}_ee", arm_joint_indices=list(range(6)),
            gripper_joint_indices=[6, 7], gripper_scale=(-0.01, 0.044),
            gripper_move={"sign": 1, "mimic": [["joint8", 1.0, 0.0]]},
            ee_type="gripper",
        )
        for side in ("left", "right")
    ]
    env.robot_manager.robot_list = robots
    env.robot_manager.target_arm_nums = 2
    env.robot_manager.get_end_effector_real_val = (
        lambda _robot, env_idx_list: {index: [-0.01, -0.01] for index in env_idx_list}
    )
    env.convert_policy_action = lambda *_args: (_ for _ in ()).throw(AssertionError("legacy conversion called"))
    return env


def make_command(seq: int, *, expires: float = 0.035) -> CanonicalCommand:
    return CanonicalCommand.from_dict({
        "episode_id": "episode-1", "command_seq": seq, "issued_sim_ts": 0.0,
        "apply_after_sim_ts": 0.01, "expires_at_sim_ts": expires,
        "plan_id": "plan-1", "action_space": "joint_position",
        "groups": {"left_arm": [0.1] * 6 + [1.0], "right_arm": [0.2] * 6 + [0.0]},
    })


class CanonicalRoboDojoTests(unittest.TestCase):
    def test_mapper_accepts_preinitialized_x5_joint_names(self) -> None:
        env = make_env()
        for robot in env.robot_manager.robot_list:
            robot.arm_joints_name = [f"joint{i}" for i in range(1, 7)]
            robot.gripper_joints_name = ["joint7", "joint8"]
            del robot.arm_joint_indices
            del robot.gripper_joint_indices
        mapper = CanonicalJointMapper(env.robot_manager)
        self.assertEqual(mapper.group_dims, {"left_arm": 7, "right_arm": 7})

    def test_measured_group_layout_and_direct_command(self) -> None:
        env = make_env()
        mapper = CanonicalJointMapper(env.robot_manager)
        observation = {0: {"state": {
            "left_arm_joint_state": [0.1] * 6,
            "right_arm_joint_state": [0.2] * 6,
        }}}
        self.assertEqual(mapper.group_dims, {"left_arm": 7, "right_arm": 7})
        measured = mapper.state_payload(observation)[0]
        self.assertEqual(measured["left_arm"], [0.1] * 6 + [0.0])
        target = mapper.control_target(make_command(1))
        self.assertEqual(target["left_arm_joint_state"]["position"], [0.1] * 6)
        self.assertEqual(target["left_ee_joint_state"]["position"], [0.044])
        self.assertEqual(target["right_ee_joint_state"]["position"], [-0.01])

    def test_command_applies_once_holds_and_expires(self) -> None:
        env = make_env()
        mapper = CanonicalJointMapper(env.robot_manager)
        completed = []
        adapter = ActionAdapter(
            env, meta_control_factory=FakeMetaControl, canonical_mapper=mapper,
            on_action_complete=lambda indices: completed.append(indices),
        )
        runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.01)
        adapter.bind(runtime)
        runtime.reset(episode_id="episode-1")
        self.assertFalse(hasattr(runtime, "submit_action"))
        self.assertEqual(runtime.submit_command(make_command(1))["reason"], "accepted")
        runtime.tick()
        runtime.tick()
        self.assertEqual(len(env.robot_manager.applied), 2)
        self.assertEqual(completed, [(0,)])
        self.assertEqual(env.robot_manager.applied[0][0]["left_ee_joint_state"]["position"], [0.044])
        runtime.tick()
        runtime.tick()
        self.assertEqual(runtime.state, EpisodeState.SAFE_HOLD)
        self.assertEqual(len(env.robot_manager.applied), 3)
        self.assertEqual(env.physics_steps, 4)
        self.assertIsNone(adapter._canonical_target)
        runtime.reset(episode_id="episode-2")
        runtime.tick()
        self.assertEqual(len(env.robot_manager.applied), 3)

    def test_rejects_invalid_gripper_before_any_control(self) -> None:
        env = make_env()
        mapper = CanonicalJointMapper(env.robot_manager)
        adapter = ActionAdapter(env, meta_control_factory=FakeMetaControl, canonical_mapper=mapper)
        invalid = CanonicalCommand.from_dict({
            **make_command(1).to_dict(),
            "groups": {"left_arm": [0.0] * 6 + [1.1], "right_arm": [0.0] * 7},
        })
        with self.assertRaisesRegex(ValueError, "gripper"):
            adapter.apply_command(invalid)
        self.assertEqual(env.robot_manager.applied, [])

    def test_manimux_profile_registers_canonical_stream(self) -> None:
        source = Path(__file__).resolve().parents[1] / "async_config/profiles/manimux_zero_delay.yml"
        profile = load_profile(source)
        self.assertIn("proprio.canonical_joint_state", profile.streams)
        self.assertIn("camera.cam_head.rgb", profile.streams)
        fixed = load_profile(source.with_name("manimux_fixed_delay.yml"))
        runtime = fixed.create_runtime({name: lambda _stream, ts: ts for name in fixed.streams})
        self.assertAlmostEqual(runtime.command_delay_s, 0.02)
        self.assertAlmostEqual(fixed.streams["proprio.canonical_joint_state"].latency_ms, 3.0)
        self.assertAlmostEqual(fixed.streams["camera.cam_head.rgb"].latency_ms, 80.0)

    def test_pi05_fixed_delay_only_delays_commands(self) -> None:
        source = Path(__file__).resolve().parents[1] / "async_config/profiles/manimux_pi05_fixed_delay.yml"
        profile = load_profile(source)
        self.assertTrue(all(stream.latency_ms == 0.0 for stream in profile.streams.values()))
        self.assertEqual(profile.commands.apply_delay_ms, 20.0)
        runtime = profile.create_runtime({name: lambda _stream, ts: ts for name in profile.streams})
        self.assertAlmostEqual(runtime.command_delay_s, 0.02)
        self.assertTrue(all(model.latency_s == 0.0 for model in runtime._latency_models.values()))

    def make_bundle(self, *, step_limit=5, success_after=1):
        env = make_env()
        env.reward_manager = FakeRewardManager(success_after=success_after)
        env.step_lim = step_limit
        env.take_action_cnt = [0]
        env.success = [True]
        env.end_flag = [False]
        env.run_reward = lambda: None
        env.reset = lambda **_kwargs: None

        class Observations:
            collect_freq = 25.0

            def render_for_capture(self):
                return None

            def get_obs(self, env_idx_list=None):
                return {0: {"state": {
                    "left_arm_joint_state": np.zeros(6),
                    "right_arm_joint_state": np.zeros(6),
                }, "vision": {
                    name: {"color": np.zeros((2, 3, 3), dtype=np.uint8)}
                    for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")
                }}}

        env.obs_manager = Observations()
        source = Path(__file__).resolve().parents[1] / "async_config/profiles/manimux_zero_delay.yml"
        bundle = build_robodojo_runtime(
            env, load_profile(source), meta_control_factory=FakeMetaControl,
        )
        return env, bundle

    def test_factory_reset_physics_reward_and_result(self) -> None:
        env, bundle = self.make_bundle()
        runtime = bundle.runtime
        runtime.reset(episode_id="episode-1")
        runtime.tick()
        self.assertEqual(runtime.read_snapshot(("proprio.canonical_joint_state",))["packets"][
            "proprio.canonical_joint_state"
        ]["packet"]["payload"][0]["left_arm"], [0.0] * 7)
        self.assertTrue(runtime.submit_command(make_command(1))["accepted"])
        for _ in range(8):
            runtime.tick()
        self.assertEqual(env.take_action_cnt, [0])
        self.assertEqual(env.reward_manager.steps, 0)
        runtime.tick()
        self.assertEqual(env.physics_steps, 10)
        self.assertEqual(runtime.state, EpisodeState.SUCCEEDED)
        self.assertEqual(env.take_action_cnt, [1])
        self.assertEqual(runtime.result()["result"]["action_count"], 1)
        self.assertEqual(runtime.metrics()["commands"]["last_applied"]["plan_id"], "plan-1")
        self.assertEqual(runtime.metrics()["commands"]["last_applied"]["command_seq"], 1)

    def test_500_evaluation_steps_always_take_20_simulated_seconds(self) -> None:
        for mode in ("no_commands", "expired_hold", "identical_targets"):
            with self.subTest(mode=mode):
                env, bundle = self.make_bundle(step_limit=500, success_after=None)
                runtime = bundle.runtime
                runtime.reset(episode_id="episode-1")
                if mode == "expired_hold":
                    runtime.submit_command(make_command(1))
                for tick in range(4999):
                    if mode == "identical_targets" and tick % 10 == 0:
                        runtime.submit_command(CanonicalCommand.from_dict({
                            **make_command(tick // 10 + 1, expires=100).to_dict(),
                            "apply_after_sim_ts": runtime.clock.now(),
                        }))
                    runtime.tick()
                self.assertEqual(bundle.task.status().action_count, (499,))
                self.assertFalse(bundle.task.status().done[0])
                runtime.tick()
                self.assertEqual(runtime.state, EpisodeState.FAILED)
                self.assertEqual(env.physics_steps, 5000)
                self.assertEqual(env.take_action_cnt, [500])
                self.assertEqual(env.reward_manager.steps, 500)
                self.assertAlmostEqual(runtime.clock.now(), 20.0)
                result = runtime.result()["result"]
                self.assertEqual(result["evaluation_steps"], 500)
                self.assertEqual(result["evaluation_dt_s"], .04)
                applied = runtime.metrics()["runtime"]["commands"]["applied"]
                self.assertEqual(applied, {"no_commands": 0, "expired_hold": 1,
                                          "identical_targets": 500}[mode])

    def test_reset_discards_partial_evaluation_period(self) -> None:
        _, bundle = self.make_bundle(success_after=None)
        runtime = bundle.runtime
        runtime.reset(episode_id="episode-1")
        for _ in range(9):
            runtime.tick()
        runtime.reset(episode_id="episode-2")
        runtime.tick()
        self.assertEqual(bundle.task.status().action_count, (0,))


if __name__ == "__main__":
    unittest.main()
