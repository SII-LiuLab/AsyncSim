"""CPU fixture executing the checked-out RoboDojo native planner methods."""
import ast
from copy import deepcopy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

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
