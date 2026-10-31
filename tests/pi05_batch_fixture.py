"""Execute the deployed adapter methods on CPU without importing model weights."""

import ast
from pathlib import Path
from typing import Any

import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "manimux/XPolicyLab/policy/Pi_05/model.py"


def adapter_type():
    tree = ast.parse(SOURCE.read_text())
    model = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Model")
    model.bases = []
    methods = {"update_obs", "update_obs_batch", "get_action", "get_action_batch", "reset", "warmup"}
    model.body = [n for n in model.body if isinstance(n, ast.FunctionDef) and n.name in methods]
    helpers = {"stack_obs", "slice_stacked_obs", "encode_obs", "encode_yam_obs", "ensure_chw_uint8", "extract_image"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in helpers]
    namespace = {"np": np, "Any": Any}
    exec(compile(ast.Module(body=[*nodes, model], type_ignores=[]), str(SOURCE), "exec"), namespace)
    return namespace["Model"]


def observation(env_id):
    return {"env_idx": env_id, "state": np.full(4, env_id, dtype=np.float32),
            "images": {k: np.full((3, 8, 8), env_id, dtype=np.uint8)
                       for k in ("cam_high", "cam_left_wrist", "cam_right_wrist")},
            "instruction": f"task {env_id}"}


def make_adapter(policy):
    model = adapter_type()()
    model.observation_window = None
    model._latest_env_idx_list = [0]
    model.action_type, model.observation_profile = "joint", "aloha"
    model.robot_action_dim_info = None
    model.action_horizon, model.action_dim, model.num_steps = 3, 4, 10
    model.inference_seed = 0
    model.policy = policy
    return model
