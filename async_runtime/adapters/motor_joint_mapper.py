"""Map physical motor positions without IK, scaling or interpolation."""

import math
from copy import deepcopy

import numpy as np


def motor_control_config(robot_manager, worker_python):
    """Export only robot metadata; the simulator never imports the client solver."""
    mapper = MotorJointMapper(robot_manager)
    robots = []
    for robot in mapper.robots.values():
        robots.append({
            "robot_name": robot.robot_name, "prefix": robot.arm_name.removesuffix("_arm"),
            "arm": robot_manager.process_name(robot.arm_name),
            "grip": robot_manager.process_name(robot.gripper_name),
            "joint_names": list(robot.arm_joints_name), "yml_path": robot.curobo_yml_path,
            "base_pose": np.asarray(robot.entity_origin_pose).tolist(),
            "scale": np.asarray(robot.gripper_scale).tolist(),
            "sign": float(robot.gripper_move["sign"]), "mimic": list(robot.gripper_move["mimic"]),
        })
    return {"worker_python": str(worker_python), "robots": robots}


def physical_motor_control_factory(base):
    class PhysicalMotorControl(base):
        def get_action(self, robot_manager, env_idx):
            del env_idx
            return {name: ({"position": deepcopy(self.control_info_dict[name]["position"]),
                            "velocity": deepcopy(self.control_info_dict[name].get("velocity", 0))}
                           if name in self.control_info_dict else None)
                    for name in robot_manager.get_robot_obs_name()}
    return PhysicalMotorControl


class MotorJointMapper:
    def __init__(self, robot_manager):
        self.robot_manager = robot_manager
        self.robots = {r.arm_name: r for r in robot_manager.robot_list
                       if r.type == "target" and r.robot_type == "arm"}
        sizes = {
            name: (len(getattr(r, "arm_joint_indices", getattr(r, "arm_joints_name", ()))),
                   len(getattr(r, "gripper_joint_indices", getattr(r, "gripper_joints_name", ()))))
            for name, r in self.robots.items()
        }
        self.group_dims = {name: sum(size) for name, size in sizes.items()}
        if len(self.robots) != 2 or any(size != (6, 2) for size in sizes.values()):
            raise ValueError("physical motor interface requires two six-joint/two-finger X5 groups")

    def state_payload(self, observations):
        result = {}
        for index, observation in observations.items():
            groups = {}
            for name, robot in self.robots.items():
                arm = observation["state"][self.robot_manager.process_name(robot.arm_name)]
                grip = self.robot_manager.get_end_effector_real_val(robot, env_idx_list=[index])[index]
                values = [float(v) for v in arm] + [float(v) for v in grip]
                if len(values) != self.group_dims[name] or not all(map(math.isfinite, values)):
                    raise ValueError("invalid measured physical motor state")
                groups[name] = values
            result[int(index)] = groups
        return result

    def control_target(self, command):
        if set(command.groups) != set(self.group_dims):
            raise ValueError("physical motor groups mismatch")
        result = {}
        for name, robot in self.robots.items():
            values = list(command.groups[name])
            if len(values) != self.group_dims[name] or not all(map(math.isfinite, values)):
                raise ValueError("invalid physical motor target")
            result[self.robot_manager.process_name(robot.arm_name)] = {"position": values[:6]}
            result[self.robot_manager.process_name(robot.gripper_name)] = {"position": values[6:]}
        return result
