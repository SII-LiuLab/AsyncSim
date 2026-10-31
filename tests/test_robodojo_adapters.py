from __future__ import annotations

from copy import deepcopy
import unittest

from async_runtime.adapters import RenderAdapter, SensorAdapter, TaskAdapter
from async_runtime.adapters.render_adapter import SceneRenderCoordinator
from async_runtime.clock import DeterministicClock
from async_runtime.episode import AsyncEpisodeRuntime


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
    def test_scheduled_render_uses_the_explicit_native_fence(self):
        calls = []
        render = SceneRenderCoordinator(lambda: calls.append("native"))
        render.render()
        self.assertEqual(calls, ["native"] * 3)
        self.assertEqual(render.epoch, 1)
        render.render()
        self.assertEqual(calls, ["native"] * 6)
        self.assertEqual(render.epoch, 2)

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
        self.assertEqual(len(runtime.poll("proprio.joint_state")), 3)
        self.assertEqual(len(runtime.poll("camera.front.rgb")), 2)
        self.assertEqual(obs_manager.render_calls, 2)

    def test_vision_callback_runs_once_for_coalesced_camera_streams(self) -> None:
        obs_manager = FakeObsManager()
        snapshots = []
        sensors = SensorAdapter(
            obs_manager, render_adapter=RenderAdapter(obs_manager),
            on_vision_snapshot=snapshots.append,
        )
        sensors.capture("camera.front.rgb", 0.0)
        sensors.capture("camera.front.depth", 0.0)
        self.assertEqual(len(snapshots), 1)
        sensors.capture("camera.front.rgb", 0.1)
        self.assertEqual(len(snapshots), 2)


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
    def test_reward_uses_control_steps_and_reports_success(self) -> None:
        env = FakeTaskEnv(success_after=2)
        adapter = TaskAdapter(env)
        adapter.reset(seed=7)
        first = adapter.control_step_complete()
        second = adapter.control_step_complete()
        self.assertEqual(first.action_count, (1,))
        self.assertEqual(second.done, (True,))
        self.assertEqual(second.success, (True,))
        self.assertEqual(env.reset_calls, [{"seed": 7}])
        self.assertEqual(env.reward_setup_calls, 1)
        self.assertEqual(env.reward_manager.init_calls, 1)
        self.assertEqual(env.take_action_cnt, [2])

    def test_step_limit_finishes_failed_episode(self) -> None:
        env = FakeTaskEnv(success_after=None)
        adapter = TaskAdapter(env, step_limit=2)
        adapter.reset()
        adapter.control_step_complete()
        status = adapter.control_step_complete()
        self.assertEqual(status.done, (True,))
        self.assertEqual(status.success, (False,))
        self.assertEqual(adapter.result()["success_rate"], 0.0)

    def test_environment_failure_flag_finishes_episode(self) -> None:
        env = FakeTaskEnv(success_after=None)
        adapter = TaskAdapter(env)
        adapter.reset()
        env.success[0] = False
        status = adapter.control_step_complete()
        self.assertEqual(status.done, (True,))
        self.assertEqual(status.success, (False,))
        self.assertEqual(env.end_flag, [True])
