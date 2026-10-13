#!/usr/bin/env python3
"""以独立 URDF/USD 关节链和可选 PhysX 测量验证 ManiMux X5 模型。"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manimux"))

from manimux.embodiments.robot.base import RobotModel  # noqa: E402


def transform(position, rotation):
    pose = np.eye(4)
    pose[:3, 3], pose[:3, :3] = position, rotation
    return pose


def pose_wxyz(values):
    values = np.asarray(values)
    return transform(values[:3], Rotation.from_quat(values[[4, 5, 6, 3]]).as_matrix())


def pose_errors(actual, expected):
    return [
        float(np.linalg.norm(actual[:3, 3] - expected[:3, 3])),
        float(Rotation.from_matrix(actual[:3, :3].T @ expected[:3, :3]).magnitude()),
    ]


def urdf_chain(path):
    root = ET.parse(path).getroot()
    rows = []
    for i in range(1, 7):
        joint = root.find(f"joint[@name='joint{i}']")
        origin = joint.find("origin")
        xyz = np.fromstring(origin.get("xyz"), sep=" ")
        rpy = np.fromstring(origin.get("rpy"), sep=" ")
        rows.append((
            transform(xyz, Rotation.from_euler("xyz", rpy).as_matrix()),
            np.fromstring(joint.find("axis").get("xyz"), sep=" "), np.eye(4),
        ))
    return rows


def usd_chain(path):
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(str(path))
    if UsdGeom.GetStageMetersPerUnit(stage) != 1:
        raise ValueError("X5 USD must use metres")
    joints = {p.GetName(): UsdPhysics.RevoluteJoint(p) for p in stage.Traverse()
              if p.IsA(UsdPhysics.RevoluteJoint)}
    rows, limits = [], []
    for i in range(1, 7):
        joint = joints[f"joint{i}"]
        frames = []
        for side in (0, 1):
            p = getattr(joint, f"GetLocalPos{side}Attr")().Get()
            q = getattr(joint, f"GetLocalRot{side}Attr")().Get()
            r = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
            frames.append(transform(p, r))
        axis = np.eye(3)["XYZ".index(joint.GetAxisAttr().Get())]
        rows.append((frames[0], axis, np.linalg.inv(frames[1])))
        limits.append(np.radians([joint.GetLowerLimitAttr().Get(), joint.GetUpperLimitAttr().Get()]))
    return rows, np.array(limits)


def chain_fk(chain, joints):
    pose = np.eye(4)
    for (parent, axis, child_inverse), angle in zip(chain, joints, strict=True):
        motion = transform(np.zeros(3), Rotation.from_rotvec(axis * angle).as_matrix())
        pose = pose @ parent @ motion @ child_inverse
    return pose


def summarize(errors):
    if not errors:
        return {"samples": 0, "max_position_error_m": None, "max_rotation_error_rad": None}
    values = np.asarray(errors)
    return {"samples": len(errors), "max_position_error_m": float(values[:, 0].max()),
            "max_rotation_error_rad": float(values[:, 1].max())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=ROOT / "RoboDojo/Assets/Robots/x5")
    parser.add_argument("--isaac-samples", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--samples", type=int, default=256)
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    assembly = RobotModel.from_config(
        ROOT / "manimux/manimux/configs/embodiment/robot/robodojo_x5_dual.yaml"
    )
    model = assembly.kinematics.models["left_arm"]
    urdf = urdf_chain(args.assets / "X5A.urdf")
    usd, usd_limits = usd_chain(args.assets / "ARX.usd")
    rng = np.random.default_rng(args.seed)
    urdf_errors, usd_errors, ik_errors, durations = [], [], [], []
    failures = []
    for i in range(args.samples):
        q = np.r_[rng.uniform(-2.4, 2.4, 6), rng.uniform()]
        actual = model.fk(q)
        urdf_errors.append(pose_errors(actual, chain_fk(urdf, q[:6])))
        usd_errors.append(pose_errors(actual, chain_fk(usd, q[:6])))
        seed = q.copy()
        seed[:6] += rng.uniform(-.025, .025, 6)
        start = time.perf_counter()
        result = model.ik(actual, seed, fixed_coordinates={"gripper": float(q[6])})
        durations.append((time.perf_counter() - start) * 1e3)
        if result.converged:
            ik_errors.append(pose_errors(model.fk(result.joints), actual))
        else:
            failures.append({"sample": i, "reason": result.reason})
    report = {
        "seed": args.seed, "urdf": summarize(urdf_errors), "usd": summarize(usd_errors),
        "usd_limit_max_difference_rad": float(np.abs(
            np.array(model.joint_position_limits()).T - usd_limits).max()),
        "ik": {**summarize(ik_errors), "failed": failures,
               "seed_perturbation_rad": .025,
               "median_time_ms": float(np.median(durations)),
               "p95_time_ms": float(np.percentile(durations, 95))},
        "isaac": None,
        "asset_sha256": {
            name: hashlib.sha256((args.assets / name).read_bytes()).hexdigest()
            for name in ("X5A.urdf", "ARX.usd", "robot_config.yml")
        },
    }
    if args.isaac_samples:
        capture = json.loads(args.isaac_samples.read_text())
        for name, digest in capture["asset_sha256"].items():
            if report["asset_sha256"][name] != digest:
                raise ValueError(f"Isaac capture uses different assets: {name}")
        errors = []
        for item in capture["samples"]:
            source = dict(zip(item["joint_names"], item["measured_joints"], strict=True))
            q = np.array([source[f"joint{i}"] for i in range(1, 7)] + [.5])
            base = pose_wxyz(item["base_pose_wxyz"])
            actual = base @ assembly.kinematics.models[item["group"]].fk(q)
            errors.append(pose_errors(actual, pose_wxyz(item["link6_pose_wxyz"])))
        report["isaac"] = {**summarize(errors), "source": capture["source"]}
    report["passed"] = bool(
        report["urdf"]["max_position_error_m"] < 1e-10
        and report["urdf"]["max_rotation_error_rad"] < 1e-10
        and report["usd"]["max_position_error_m"] < 1e-6
        and report["usd"]["max_rotation_error_rad"] < 1e-6
        and report["usd_limit_max_difference_rad"] < 1e-6
        and not failures
        and report["ik"]["max_position_error_m"] <= model.position_tolerance
        and report["ik"]["max_rotation_error_rad"] <= model.orientation_tolerance
        and (report["isaac"] is None or (
            report["isaac"]["max_position_error_m"] < 1e-4
            and report["isaac"]["max_rotation_error_rad"] < 1e-3
        ))
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
