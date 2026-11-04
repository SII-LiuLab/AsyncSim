"""CPU contract tests; native methods execute directly from frozen upstream bytes."""

import ast
from copy import deepcopy
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manimux"))

from async_runtime.adapters.canonical_joint_mapper import CanonicalJointMapper
from async_runtime.adapters.native_eef import NativeEEFActionAdapter
from async_runtime.canonical_command import CanonicalCommand
from async_runtime.episode import AsyncEpisodeRuntime
from manimux.cli import load_config
from manimux.policy_adapter import build_policy_adapter
from manimux.runtime.asyncsim import AsyncSimRuntime
from manimux.types import ActionContext, InferenceRequest, ObservationSnapshot, RobotState, SensorFrame


def config():
    result = load_config(
        ROOT / "manimux/manimux/configs/experiments/asyncsim/robodojo_openwam_insert_key.yaml",
        local=ROOT / "manimux/manimux/configs/local/asyncsim_openwam.example.yaml",
    )
    result["robot"].update(config=None, group_dims={"left_arm": 8, "right_arm": 8})
    result["robot"]["options"].update(command_action_space="eef_pose", state_stream="proprio.canonical_eef_state")
    result["policy"]["adapter"]["type"] = "manimux.policy_adapter.openwam.native_eef:OpenWAMNativeEEFAdapter"
    result["run"].update(control_period_alignment="plan", ablation_mode="fresh_async")
    return result


def native_fixture():
    path = ROOT / "RoboDojo/src/eval_client/eval_env.py"
    tree = ast.parse(path.read_text())
    native = next(node for node in ast.walk(tree) if isinstance(node, ast.ClassDef) and node.name == "EvalEnv")
    methods = {"take_action", "take_action_batch", "process_control_info", "validate_action_dict", "get_action_type"}
    nodes = [node for node in native.body if isinstance(node, ast.FunctionDef) and node.name in methods]
    namespace = {"np": np, "deepcopy": deepcopy}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    spec = importlib.util.spec_from_file_location("native_control_fixture", ROOT / "RoboDojo/env/robot_manager/control_manager.py")
    controls = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(controls)

    class Env:
        num_envs = 1
        native_eef_control = True
        step_lim = 1050
        physx_monitor_enabled = False
        interact = False
        robot_action_dim_info = {"arm_dim": [6, 6], "ee_dim": [1, 1]}

        def __init__(self):
            self.take_action_cnt = [0]
            self.end_flag = [False]
            self.obs_manager = SimpleNamespace(collect_interval=10)
            self.sim = SimpleNamespace(_sim_step_counter=0)
            self.targets = []
            self.ik_calls = 0
            self.reward_calls = 0
            robots = [SimpleNamespace(type="target", robot_type="arm", arm_name=f"{side}_arm",
                gripper_name=f"{side}_ee", ee_type="gripper", arm_joint_indices=list(range(6)),
                gripper_joint_indices=[6, 7], gripper_scale=(0., 1.),
                gripper_move={"sign": 1, "mimic": [None, 1., 0.]}) for side in ("left", "right")]
            self.robot_manager = SimpleNamespace(robot_list=robots, target_arm_nums=2,
                process_name=lambda value: value + "_joint_state", restore_name=lambda value: value.removesuffix("_joint_state"),
                get_joint=lambda robot, env_idx_list: {0: [0.] * 6},
                get_end_effector_real_val=lambda robot, env_idx_list: {0: [0., 0.]},
                get_robot_obs_name=lambda: [f"{side}_{part}_joint_state" for side in ("left", "right") for part in ("arm", "ee")],
                get_robot_by_gripper_name=lambda name: next(r for r in robots if r.gripper_name == name),
                solve_ik=self.solve_ik, control_robot=self.control_robot)
            self.robot_manager.control_manager = controls.ControlManager(1, self.robot_manager)
            self.reward_manager = SimpleNamespace(step=self.reward_step)

        def solve_ik(self, *, target_pose, env_idx, robot):
            self.ik_calls += 1
            return {"status": "Success", "joint_value": [target_pose[0]] * 6}

        def control_robot(self, *, meta_control_list):
            self.targets.append(deepcopy(meta_control_list[0].get_action(self.robot_manager, 0)))

        def sim_step(self, render=False):
            self.sim._sim_step_counter += 1

        def reward_step(self, **kwargs):
            self.reward_calls += 1

        def is_episode_end(self):
            pass

        def have_empty(self, indices):
            return bool(self.robot_manager.control_manager.get_empty(indices))

        def step(self, env_idx_list):
            self.control_robot(meta_control_list=self.robot_manager.control_manager.pop(env_idx_list))
            self.sim_step()

    for name in methods:
        setattr(Env, name, namespace[name])
    return Env, controls.MetaControl


class NativeEEFTests(unittest.TestCase):
    def command(self, seq=1):
        return CanonicalCommand("e", seq, 0., 0., 10., "p", "eef_pose", {
            "left_arm": (.1, .2, .3, 1., 0., 0., 0., .5),
            "right_arm": (.2, .3, .4, 1., 0., 0., 0., .8),
        })

    def test_protocol_is_explicit_and_defaults_stay_joint(self):
        runtime = AsyncEpisodeRuntime()
        runtime.set_command_handlers({"left_arm": 8, "right_arm": 8}, lambda command: None)
        runtime.reset(episode_id="e")
        self.assertEqual(runtime.submit_command(self.command())["reason"], "action_space_mismatch")
        runtime = AsyncEpisodeRuntime()
        runtime.set_command_handlers({"left_arm": 8, "right_arm": 8}, lambda command: None, action_space="eef_pose")
        runtime.reset(episode_id="e")
        self.assertTrue(runtime.submit_command(self.command())["accepted"])

    def test_actual_native_planner_and_queue_match_blocking_execution(self):
        Env, MetaControl = native_fixture()
        native, asynchronous = Env(), Env()
        adapter = NativeEEFActionAdapter(asynchronous, canonical_mapper=CanonicalJointMapper(asynchronous.robot_manager),
                                         meta_control_factory=MetaControl)
        item = self.command()
        action = {}
        for name, vector in item.groups.items():
            prefix = name.removesuffix("_arm")
            action[f"{prefix}_ee_pose"] = list(vector[:7])
            action[f"{prefix}_ee_joint_state"] = [vector[7]]
        native.take_action(action)
        adapter.apply_command(item)
        self.assertEqual(asynchronous.sim._sim_step_counter, 0)
        self.assertEqual(asynchronous.take_action_cnt, [0])
        self.assertEqual(asynchronous.reward_calls, 0)
        for tick in range(10):
            adapter.advance(tick * .004, .004)
        for actual, expected in zip(asynchronous.targets, native.targets, strict=True):
            for key in actual:
                np.testing.assert_array_equal(actual[key]["position"], expected[key]["position"])
        self.assertEqual(asynchronous.ik_calls, 2)
        for tick in range(10):
            adapter.advance(tick * .004, .004)
        self.assertEqual(asynchronous.ik_calls, 2, "holding must not repeatedly solve IK")
        self.assertEqual(adapter.native_ticks, 10)
        self.assertEqual(adapter.audit()["commands"][0]["groups"]["left_arm"], list(item.groups["left_arm"]))
        adapter.apply_command(self.command(2))
        adapter.release_command()
        self.assertTrue(asynchronous.robot_manager.control_manager.control_queue[0].is_empty())
        adapter.reset()
        self.assertEqual(adapter.records, [])

    def test_passthrough_preserves_model_observation_and_exact_plan_rows(self):
        cfg = config()
        adapter = build_policy_adapter(cfg["robot"], cfg["policy"])
        self.assertIsNone(adapter.kinematics)
        groups = {name: np.array([.1, .2, .3, 1., 0., 0., 0., .5]) for name in cfg["robot"]["group_dims"]}
        raw_state = {f"{side}_arm_joint_state": [.2] * 6 for side in ("left", "right")}
        raw_state.update({f"{side}_ee_joint_state": [.7] for side in ("left", "right")})
        poses = {f"{side}_ee_pose": [.1, .2, .3, 1., 0., 0., 0.] for side in ("left", "right")}
        packets = {name: {"payload": {0: state}} for name, state in
                   (("proprio.joint_state", raw_state), ("proprio.ee_pose", poses))}
        frames = {name: SensorFrame(name, np.zeros((2, 2, 3), dtype=np.uint8), 100, 1)
                  for name in ("head", "left_wrist", "right_wrist")}
        observation = ObservationSnapshot(RobotState(groups, 100, 1), frames, packets)
        policy_view = adapter.build_observation(observation)
        for name in groups:
            np.testing.assert_array_equal(policy_view.state.groups[name], [.2] * 6 + [.7])
        request = adapter.prepare_request(InferenceRequest("s", 1, 100, 1000, policy_view))
        self.assertEqual(set(request.model_state), set(poses))
        raw_groups = {name: np.tile(row, (32, 1)) for name, row in groups.items()}
        for rows in raw_groups.values():
            rows[:, 0] += np.arange(32) * .001
        raw = {"format": "pose", "actions": raw_groups}
        chunk = adapter.decode_action(raw, ActionContext(1, 100, 200))
        runtime = AsyncSimRuntime(cfg, client=SimpleNamespace())
        runtime._last_command = deepcopy(groups)
        runtime._timeline_now_ns = 1_000_000_000
        sent = []
        runtime.robot.send_command = lambda command: sent.append(command) or {"accepted": True}
        runtime.execute(observation, chunk)
        for row in range(1, 32):
            runtime._timeline_now_ns = 1_000_000_000 + row * 40_000_000 + 3_000_000
            runtime.execute(observation)
        for row, command in enumerate(sent):
            for name in groups:
                np.testing.assert_array_equal(command.groups[name], raw_groups[name][row])
        with self.assertRaisesRegex(ValueError, "EEF passthrough"):
            cfg["run"]["control_period_alignment"] = "episode"
            AsyncSimRuntime(cfg, client=SimpleNamespace())


if __name__ == "__main__":
    unittest.main()
