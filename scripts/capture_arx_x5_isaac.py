#!/usr/bin/env python3
"""串行启动 RoboDojo X5 资产，采集 PhysX 关节和 link6 位姿用于离线比对。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "RoboDojo"))
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--seed", type=int, default=23)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    launcher = AppLauncher(args)
    try:
        _capture(args)
    finally:
        # 独立采集进程已同步写出 JSON；使用官方快速退出，避免 Kit 关闭阶段等待。
        launcher.app.close(wait_for_replicator=False, skip_cleanup=True)


def _capture(args):
    import hashlib

    from env.robot_manager.robot_config.x5 import get_robot_config
    from isaaclab.assets import Articulation
    import isaaclab.sim as sim_utils
    import numpy as np
    import torch
    import yaml

    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=.004, device=args.device))
    roots = yaml.safe_load((ROOT / "RoboDojo/env_cfg/robot/dual_x5.yml").read_text())["robots"]
    robots = []
    for i, spec in enumerate(roots):
        cfg = get_robot_config()
        cfg.prim_path = f"/World/Robot{i}"
        cfg.init_state.pos = tuple(spec["default_root_pos"])
        quat = np.array(spec["default_root_rot"], dtype=float)
        cfg.init_state.rot = tuple(quat / np.linalg.norm(quat))
        robots.append(Articulation(cfg))
    sim.reset()
    rng = np.random.default_rng(args.seed)
    records = []
    for sample in range(args.samples):
        for robot in robots:
            q = robot.data.default_joint_pos.clone()
            values = rng.uniform(-1.5, 1.5, 6) if sample else np.zeros(6)
            for i, name in enumerate(f"joint{j}" for j in range(1, 7)):
                q[:, robot.joint_names.index(name)] = float(values[i])
            for name in ("joint7", "joint8"):
                q[:, robot.joint_names.index(name)] = float(rng.uniform(.005, .04))
            robot.write_joint_state_to_sim(q, torch.zeros_like(q))
            robot.set_joint_position_target(q)
            robot.write_data_to_sim()
        # 使用物理推进后的同批测量值，避免拿目标关节冒充反馈。
        sim.step(render=False)
        for index, robot in enumerate(robots):
            robot.update(sim.get_physics_dt())
            joints = robot.data.joint_pos[0].detach().cpu().numpy()
            poses = robot.data.body_link_pose_w[0].detach().cpu().numpy()
            records.append({
                "sample": sample, "group": ("left_arm", "right_arm")[index],
                "joint_names": list(robot.joint_names), "measured_joints": joints.tolist(),
                "base_pose_wxyz": poses[robot.body_names.index("base_link")].tolist(),
                "link6_pose_wxyz": poses[robot.body_names.index("link6")].tolist(),
            })
    assets = ROOT / "RoboDojo/Assets/Robots/x5"
    result = {
        "source": "RoboDojo get_robot_config / IsaacLab Articulation / PhysX measured state",
        "seed": args.seed, "physics_dt": sim.get_physics_dt(),
        "asset_sha256": {
            name: hashlib.sha256((assets / name).read_bytes()).hexdigest()
            for name in ("ARX.usd", "X5A.urdf")
        },
        "samples": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"[X5] captured {len(records)} measured poses to {args.output}", flush=True)


if __name__ == "__main__":
    main()
