"""Execute ManiMux's independent RoboDojo-compatible EEF decoder per measured step."""

from copy import deepcopy
import hashlib
import json

import numpy as np

from async_runtime.adapters.native_eef import NativeEEFActionAdapter


class CompatibleEEFActionAdapter(NativeEEFActionAdapter):
    """Share the physics/queue bridge, never native IK or interpolation methods."""

    def __init__(self, *args, decoder_factory=None, **kwargs):
        super().__init__(*args, **kwargs)
        from manimux.policy_adapter.robodojo_compat import RoboDojoCompatibleDecoder

        self.robots = [robot for robot in self.robot_manager.robot_list if robot.type == "target"]
        if len(self.robots) != 2 or any(robot.ee_type != "gripper" for robot in self.robots):
            raise ValueError("compatible EEF requires two X5 target arms with grippers")
        specs = [{"robot_name": robot.robot_name, "prefix": robot.arm_name.split("_")[0],
                  "arm": self.robot_manager.process_name(robot.arm_name),
                  "grip": self.robot_manager.process_name(robot.gripper_name),
                  "joint_names": list(robot.arm_joints_name), "yml_path": robot.curobo_yml_path,
                  "base_pose": np.asarray(robot.entity_origin_pose, dtype=float).tolist(),
                  "scale": list(robot.gripper_scale), "sign": robot.gripper_move["sign"],
                  "mimic": list(robot.gripper_move["mimic"])} for robot in self.robots]
        if [spec["prefix"] for spec in specs] != ["left", "right"]:
            raise ValueError("compatible EEF requires the ordered left/right X5 arms")
        ticks = int(self.env.obs_manager.collect_interval)
        self.decoder = (decoder_factory or RoboDojoCompatibleDecoder)(specs, ticks)
        if decoder_factory is None:
            for robot in self.robots:
                own = self.decoder.solvers[robot.robot_name]
                reference = self.robot_manager.ik_solver[robot.robot_name]
                if (own.robot != reference.robot_cfg or own.scene != reference.scene_model
                        or own.names != reference.cspace_joint_names):
                    raise ValueError("compatible/native IK configuration mismatch")

    def apply_command(self, command):
        if command.action_space != "eef_pose" or set(command.groups) != set(self.group_dims):
            raise ValueError("compatible EEF command contract mismatch")
        action, measured = {}, {}
        for robot in self.robots:
            prefix = robot.arm_name.split("_")[0]
            vector = command.groups[prefix + "_arm"]
            action[prefix + "_ee_pose"] = list(vector[:7])
            grip = self.robot_manager.process_name(robot.gripper_name)
            action[grip] = [vector[7]]
            arm = self.robot_manager.process_name(robot.arm_name)
            measured[arm] = deepcopy(self.robot_manager.get_joint(robot, env_idx_list=[self.env_idx])[self.env_idx])
            measured[grip] = deepcopy(self.robot_manager.get_end_effector_real_val(
                robot, env_idx_list=[self.env_idx])[self.env_idx])
        before_step = self.env.sim._sim_step_counter
        sequence, statuses = self.decoder.decode(action, measured)
        if self.env.sim._sim_step_counter != before_step or len(sequence) != self.decoder.ticks:
            raise RuntimeError("compatible EEF decoder advanced physics or returned an invalid sequence")
        discarded = self._clear_queue()
        self.discarded_ticks += discarded
        self.control_manager.push([self.env_idx], [sequence])
        self._canonical_target = action
        self._canonical_fresh = True
        self.records.append({
            "command_seq": command.command_seq, "plan_id": command.plan_id,
            "groups": {name: list(values) for name, values in command.groups.items()},
            "interpolation_ticks": len(sequence), "discarded_previous_ticks": discarded,
            "ik_status": statuses,
            "measured_seed": {name: np.asarray(value).tolist() for name, value in measured.items()},
            "control_sequence_sha256": hashlib.sha256(json.dumps(
                sequence, sort_keys=True, default=lambda value: value.tolist(),
            ).encode()).hexdigest(),
        })

    def audit(self):
        return {"action_space": "eef_pose", "manimux_ik": True, "manimux_interpolation": True,
                "robodojo_interpolation": False, "physics_during_inference": True,
                "planner": "manimux.policy_adapter.robodojo_compat.RoboDojoCompatibleDecoder",
                "ik_seed": "current_measured_joint_state", "interpolation_rule": "linear_80pct_then_hold",
                "commands": self.records, "control_physics_ticks": self.native_ticks,
                "discarded_pending_ticks": self.discarded_ticks}
