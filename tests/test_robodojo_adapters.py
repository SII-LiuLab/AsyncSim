from __future__ import annotations

from copy import deepcopy
import unittest

from async_benchmark import (
    ActionProfile,
    AsyncProfile,
    ClockProfile,
    StreamProfile,
    build_robodojo_runtime,
)
from async_runtime.adapters import ActionAdapter, RenderAdapter, RoboDojoActionConverter, SensorAdapter, TaskAdapter
from async_runtime.clock import DeterministicClock
from async_runtime.episode import AsyncEpisodeRuntime
from async_runtime.packet import ActionPacket


class FakeObsManager:
    def __init__(self) -> None:
        self.render_calls = 0
        self.obs_calls = 0

    def render_for_capture(self) -> None:
        self.render_calls += 1

    def get_obs(self, env_idx_list=None):
        self.obs_calls += 1
        indices = (0,) if env_idx_list is None else env_idx_list
        return {
            index: {
                "vision": {"front": {"color": f"rgb-{self.render_calls}", "depth": "depth"}},
                "state": {"arm_joint_state": [index, 1], "ee_pose": [index, 2]},
                "action": {},
                "instruction": f"instruction-{index}",
            }
            for index in indices
        }


class RenderAndSensorAdapterTests(unittest.TestCase):
    def test_streams_are_extracted_and_camera_fence_is_coalesced(self) -> None:
        obs_manager = FakeObsManager()
        render = RenderAdapter(obs_manager)
        sensors = SensorAdapter(obs_manager, env_idx_list=[0], render_adapter=render)

        joint_state = sensors.capture("proprio.joint_state", 0.0)
        rgb = sensors.capture("camera.front.rgb", 0.0)
        depth = sensors.capture("camera.front.depth", 0.0)

        self.assertEqual(joint_state, {0: {"arm_joint_state": [0, 1]}})
        self.assertEqual(rgb, {0: "rgb-1"})
        self.assertEqual(depth, {0: "depth"})
        self.assertEqual(obs_manager.obs_calls, 2)
        self.assertEqual(render.render_count, 1)

        sensors.capture("camera.front.rgb", 0.1)
        self.assertEqual(render.render_count, 2)
        sensors.reset()
        self.assertEqual(render.render_count, 0)

    def test_unknown_or_missing_stream_is_rejected(self) -> None:
        obs_manager = FakeObsManager()
        sensors = SensorAdapter(obs_manager, render_adapter=RenderAdapter(obs_manager))
        with self.assertRaises(KeyError):
            sensors.capture("camera.wrist.rgb", 0.0)
        with self.assertRaises(KeyError):
            sensors.capture("unknown", 0.1)

    def test_runtime_schedules_rgb_and_proprio_at_independent_rates(self) -> None:
        obs_manager = FakeObsManager()
        sensors = SensorAdapter(obs_manager, env_idx_list=[0], render_adapter=RenderAdapter(obs_manager))
        runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.1)
        runtime.register_stream("proprio.joint_state", 10.0, sensors.capture, capacity=8)
        runtime.register_stream("camera.front.rgb", 5.0, sensors.capture, capacity=8)
        runtime.add_reset_handler(sensors.reset)
        runtime.reset(episode_id="episode-1")

        runtime.tick()
        runtime.tick()

        proprio = runtime.poll("proprio.joint_state")
        rgb = runtime.poll("camera.front.rgb")
        self.assertEqual(len(proprio), 3)
        self.assertEqual(len(rgb), 2)
        self.assertEqual(obs_manager.render_calls, 2)


class FakeMetaControl:
    def __init__(self, control):
        self.control = dict(control)


class FakeControlManager:
    def __init__(self, num_envs: int) -> None:
        self.prev_control = [None] * num_envs

    def update_current_missing_ctrl_info(self, env_idx, meta_control):
        return meta_control

    def update_prev_control(self, env_idx, meta_control):
        self.prev_control[env_idx] = deepcopy(meta_control.control)


class FakeRobotManager:
    def __init__(self, num_envs: int) -> None:
        self.control_manager = FakeControlManager(num_envs)
        self.applied = []

    def control_robot(self, meta_control_list):
        self.applied.append([item.control if isinstance(item, FakeMetaControl) else item for item in meta_control_list])


class FakeControlEnv:
    def __init__(self, num_envs: int = 1) -> None:
        self.num_envs = num_envs
        self.robot_manager = FakeRobotManager(num_envs)
        self.physics_steps = 0

    def sim_step(self, render=True):
        self.physics_steps += 1


def make_action(seq: int, action, *, hold: bool = True) -> ActionPacket:
    return ActionPacket(
        episode_id="episode-1",
        seq=seq,
        issued_ts=0.0,
        apply_after=0.0,
        action=action,
        hold=hold,
    )


class ActionAdapterTests(unittest.TestCase):
    def test_sequence_is_preemptible_and_last_target_is_held(self) -> None:
        env = FakeControlEnv()
        adapter = ActionAdapter(env, meta_control_factory=FakeMetaControl)
        packet = make_action(1, {"env_actions": {"0": [{"target": 1}, {"target": 2}]}})
        adapter.apply(packet)

        adapter.advance(0.1, 0.1)
        adapter.advance(0.2, 0.1)
        adapter.advance(0.3, 0.1)

        self.assertEqual([step[0]["target"] for step in env.robot_manager.applied], [1, 2, 2])
        self.assertEqual(env.physics_steps, 3)

        adapter.apply(make_action(2, {"target": 9}, hold=False))
        adapter.advance(0.4, 0.1)
        adapter.advance(0.5, 0.1)
        self.assertEqual([step[0]["target"] for step in env.robot_manager.applied], [1, 2, 2, 9])
        self.assertEqual(env.physics_steps, 5)

    def test_runtime_keeps_advancing_physics_without_actions(self) -> None:
        env = FakeControlEnv()
        adapter = ActionAdapter(env, meta_control_factory=FakeMetaControl)
        runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.1)
        adapter.bind(runtime)
        runtime.register_stream("proprio", 10.0, lambda _stream, _ts: env.physics_steps)
        runtime.reset(episode_id="episode-1")

        runtime.tick()
        runtime.tick()

        self.assertEqual(env.physics_steps, 2)
        self.assertEqual(runtime.get_latest("proprio").payload, 2)
        self.assertEqual(env.robot_manager.applied, [])

    def test_runtime_reset_clears_adapter_hold_state(self) -> None:
        env = FakeControlEnv()
        adapter = ActionAdapter(env, meta_control_factory=FakeMetaControl)
        runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.1)
        adapter.bind(runtime)
        runtime.reset(episode_id="episode-1")
        runtime.submit_action(make_action(1, {"target": 5}))
        runtime.tick()
        self.assertEqual(len(env.robot_manager.applied), 1)

        runtime.reset(episode_id="episode-2")
        runtime.tick()
        self.assertEqual(len(env.robot_manager.applied), 1)

    def test_expired_action_releases_adapter_hold(self) -> None:
        env = FakeControlEnv()
        adapter = ActionAdapter(env, meta_control_factory=FakeMetaControl)
        runtime = AsyncEpisodeRuntime(clock=DeterministicClock(), physics_dt=0.1)
        adapter.bind(runtime)
        runtime.reset(episode_id="episode-1")
        expiring = ActionPacket(
            episode_id="episode-1",
            seq=1,
            issued_ts=0.0,
            apply_after=0.0,
            expires_at=0.15,
            action={"target": 5},
        )
        runtime.submit_action(expiring)

        runtime.tick()
        runtime.tick()

        self.assertEqual(len(env.robot_manager.applied), 1)
        self.assertEqual(env.physics_steps, 2)

    def test_task_callback_preserves_each_policy_action_boundary(self) -> None:
        env = FakeControlEnv()
        completed = []
        adapter = ActionAdapter(
            env,
            meta_control_factory=FakeMetaControl,
            on_action_complete=lambda indices: completed.append(indices),
        )
        adapter.apply(make_action(1, {"env_actions": {0: [{"target": 1}, {"target": 2}]}}))
        adapter.advance(0.1, 0.1)
        self.assertEqual(completed, [(0,)])
        adapter.advance(0.2, 0.1)
        self.assertEqual(completed, [(0,), (0,)])

    def test_robodojo_converter_expands_each_policy_action_into_one_control_chunk(self) -> None:
        class ConvertibleEnv(FakeControlEnv):
            def convert_policy_action(self, action, env_idx):
                self.converted = getattr(self, "converted", [])
                self.converted.append((env_idx, action["target"]))
                return [{"target": action["target"] * 10 + 1}, {"target": action["target"] * 10 + 2}]

        env = ConvertibleEnv()
        completed = []
        adapter = ActionAdapter(
            env,
            converter=RoboDojoActionConverter(env),
            meta_control_factory=FakeMetaControl,
            on_action_complete=lambda indices: completed.append(indices),
        )
        adapter.apply(make_action(1, {"env_actions": {0: [{"target": 3}, {"target": 4}]}}))

        for step in range(4):
            adapter.advance(step * 0.1, 0.1)

        self.assertEqual(env.converted, [(0, 3), (0, 4)])
        self.assertEqual([step[0]["target"] for step in env.robot_manager.applied], [31, 32, 41, 42])
        self.assertEqual(completed, [(0,), (0,)])


class FakeRewardManager:
    def __init__(self, success_after: int | None = None) -> None:
        self.success_after = success_after
        self.steps = 0
        self.init_calls = 0

    def init_state(self):
        self.init_calls += 1

    def step(self, env_idx_list=None):
        self.steps += 1

    def get_reward(self, final_check=True):
        success = self.success_after is not None and self.steps >= self.success_after
        return [1.0 if success else 0.0]

    def get_score(self, reward_lst=None):
        return [100.0 if reward_lst and reward_lst[0] else 25.0]


class FakeTaskEnv:
    def __init__(self, success_after: int | None = None) -> None:
        self.num_envs = 1
        self.step_lim = 3
        self.reward_manager = FakeRewardManager(success_after)
        self.reset_calls = []
        self.reward_setup_calls = 0
        self.success = [True]
        self.end_flag = [False]
        self.take_action_cnt = [0]

    def reset(self, **kwargs):
        self.reset_calls.append(kwargs)
        self.reward_manager.steps = 0
        self.success = [True]
        self.end_flag = [False]
        self.take_action_cnt = [0]

    def run_reward(self):
        self.reward_setup_calls += 1


class TaskAdapterTests(unittest.TestCase):
    def test_reward_uses_action_steps_and_reports_success(self) -> None:
        env = FakeTaskEnv(success_after=2)
        adapter = TaskAdapter(env)
        adapter.reset(seed=7)
        first = adapter.action_applied()
        second = adapter.action_applied()

        self.assertEqual(first.action_count, (1,))
        self.assertEqual(second.done, (True,))
        self.assertEqual(second.success, (True,))
        self.assertEqual(env.reset_calls, [{"seed": 7}])
        self.assertEqual(env.reward_setup_calls, 1)
        self.assertEqual(env.reward_manager.init_calls, 1)
        self.assertEqual(env.take_action_cnt, [2])
        self.assertEqual(env.success, [True])
        self.assertEqual(env.end_flag, [True])

    def test_step_limit_finishes_failed_episode(self) -> None:
        env = FakeTaskEnv(success_after=None)
        adapter = TaskAdapter(env, step_limit=2)
        adapter.reset()
        adapter.action_applied()
        status = adapter.action_applied()

        self.assertEqual(status.done, (True,))
        self.assertEqual(status.success, (False,))
        self.assertEqual(adapter.result()["success_rate"], 0.0)

    def test_environment_failure_flag_finishes_episode(self) -> None:
        env = FakeTaskEnv(success_after=None)
        adapter = TaskAdapter(env)
        adapter.reset()
        env.success[0] = False

        status = adapter.action_applied()

        self.assertEqual(status.done, (True,))
        self.assertEqual(status.success, (False,))
        self.assertEqual(env.end_flag, [True])


class FakeAsyncRoboDojoEnv(FakeControlEnv):
    def __init__(self) -> None:
        super().__init__()
        self.obs_manager = FakeObsManager()
        self.reward_manager = FakeRewardManager(success_after=1)
        self.step_lim = 3
        self.reset_calls = []

    def reset(self, **kwargs):
        self.reset_calls.append(kwargs)
        self.reward_manager.steps = 0

    def run_reward(self):
        pass


class RoboDojoRuntimeBindingTests(unittest.TestCase):
    def test_profile_runtime_drives_task_to_auditable_result(self) -> None:
        profile = AsyncProfile(
            schema_version=1,
            name="test",
            condition="async_zero_delay",
            clock=ClockProfile("deterministic", 1.0, 0.1),
            actions=ActionProfile("latest_wins", True, 0.0, None),
            streams={"proprio": StreamProfile(10.0, 0.0, 0.0, 0.0, 4, "drop_old")},
        )
        env = FakeAsyncRoboDojoEnv()
        bundle = build_robodojo_runtime(env, profile, meta_control_factory=FakeMetaControl)
        runtime = bundle.runtime
        runtime.reset(seed=7, episode_id="episode-bound")
        runtime.submit_action(
            ActionPacket(
                episode_id="episode-bound",
                seq=0,
                issued_ts=0.0,
                apply_after=0.0,
                action={"target": 1},
            )
        )

        runtime.tick()

        self.assertEqual(runtime.state.value, "succeeded")
        self.assertEqual(env.reset_calls, [{"seed": 7}])
        result = runtime.result()["result"]
        self.assertEqual(result["success_rate"], 1.0)
        self.assertEqual(result["score"], 100.0)
        self.assertEqual(result["action_count"], 1)


if __name__ == "__main__":
    unittest.main()
