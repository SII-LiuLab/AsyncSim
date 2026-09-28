"""RoboDojo joint target mapping without policy decoding or trajectory planning."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

from async_runtime.canonical_command import CanonicalCommand


class CanonicalJointMapper:
    """Map one arm plus normalized gripper scalar to each target X5 arm."""

    def __init__(self, robot_manager: Any):
        self.robot_manager = robot_manager
        robots = [
            robot for robot in robot_manager.robot_list
            if robot.type == "target" and robot.robot_type == "arm"
        ]
        if not robots or len(robots) != robot_manager.target_arm_nums:
            raise ValueError("canonical joint mapping requires all target arms")
        self.robots = {robot.arm_name: robot for robot in robots}
        if len(self.robots) != len(robots):
            raise ValueError("target arm group names must be unique")
        self.group_dims = {}
        for robot in robots:
            low, high = robot.gripper_scale
            arm_joints = getattr(robot, "arm_joint_indices", None)
            gripper_joints = getattr(robot, "gripper_joint_indices", None)
            if arm_joints is None:
                arm_joints = getattr(robot, "arm_joints_name", ())
            if gripper_joints is None:
                gripper_joints = getattr(robot, "gripper_joints_name", ())
            if (
                robot.ee_type != "gripper" or len(arm_joints) == 0 or len(gripper_joints) != 2
                or not math.isfinite(low) or not math.isfinite(high) or high <= low
                or robot.gripper_move["sign"] not in (1, -1)
            ):
                raise ValueError("canonical mapping requires a scalar mimic gripper")
            self.group_dims[robot.arm_name] = len(arm_joints) + 1

    def state_payload(self, observations: Mapping[int, Mapping[str, Any]]) -> dict[int, dict[str, list[float]]]:
        result: dict[int, dict[str, list[float]]] = {}
        for env_idx, observation in observations.items():
            groups: dict[str, list[float]] = {}
            for name, robot in self.robots.items():
                arm = observation["state"][f"{name}_joint_state"]
                opening = self.robot_manager.get_end_effector_real_val(robot, env_idx_list=[env_idx])[env_idx]
                low, high = robot.gripper_scale
                scalar = (float(opening[0]) - low) / (high - low)
                if robot.gripper_move["sign"] == -1:
                    scalar = 1.0 - scalar
                values = [float(value) for value in arm] + [scalar]
                if len(values) != self.group_dims[name] or not all(math.isfinite(value) for value in values):
                    raise ValueError(f"invalid measured joint state for {name!r}")
                groups[name] = values
            result[int(env_idx)] = groups
        return result

    def control_target(self, command: CanonicalCommand) -> dict[str, dict[str, list[float]]]:
        if set(command.groups) != set(self.group_dims):
            raise ValueError("canonical command groups do not match target arms")
        target: dict[str, dict[str, list[float]]] = {}
        for name, robot in self.robots.items():
            vector = command.groups[name]
            if len(vector) != self.group_dims[name]:
                raise ValueError(f"canonical group {name!r} has the wrong dimension")
            opening = vector[-1]
            if not 0.0 <= opening <= 1.0:
                raise ValueError(f"canonical gripper {name!r} must be in [0, 1]")
            low, high = robot.gripper_scale
            physical = low + (opening if robot.gripper_move["sign"] == 1 else 1 - opening) * (high - low)
            target[f"{name}_joint_state"] = {
                "position": list(vector[:-1]), "velocity": [0.0] * (len(vector) - 1),
            }
            target[f"{robot.gripper_name}_joint_state"] = {"position": [physical]}
        return target
