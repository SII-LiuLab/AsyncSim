"""State histories, callback RNG and upstream scoring isolation."""

import ast
from copy import deepcopy
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from async_runtime.adapters.scene_state_adapter import SceneIntervalEvents, SceneStateAdapter
from async_runtime.adapters.scoped_reward_adapter import ScopedRewardAdapter
from async_runtime.adapters.task_adapter import TaskAdapter

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "run with RoboDojo Python for Torch state/event tests")
class SceneStateTests(unittest.TestCase):
    def test_cache_reads_leave_mutable_asset_data_in_place(self):
        class Data:
            def __init__(self, view):
                self.joint_pos = torch.tensor([[float(view.index)]])
                self.timestamp = 0.0

            def update(self, dt):
                self.timestamp += dt

        original = SimpleNamespace(joint_pos=torch.tensor([[50.0], [60.0]]))
        asset = SimpleNamespace(_data=original, root_physx_view=SimpleNamespace(prim_paths=["0", "1"]))
        tensor = SimpleNamespace(
            device="cpu", create_articulation_view=lambda path: SimpleNamespace(count=1, index=int(path))
        )
        scene = SimpleNamespace(num_envs=2, articulations={"arm": asset}, write_data_to_sim=lambda: None)
        adapter = SceneStateAdapter(scene, tensor_view=tensor, data_factory=Data)
        manager = SimpleNamespace()
        for name in ("get_joint", "get_link_pose", "get_end_effector_real_val"):
            setattr(manager, name, lambda: asset._data.joint_pos.clone())
        adapter.bind_robot_reads(manager)
        torch.testing.assert_close(manager.get_joint(), torch.tensor([[0.0], [1.0]]))
        self.assertIs(asset._data, original)
        adapter.after_fetch(0, 0.004)
        self.assertEqual([row[0].timestamp for row in adapter.data], [0.004, 0.0])
        original.joint_pos[1] = 70.0
        adapter.reset()
        self.assertIs(asset._data, original)
        self.assertEqual(original.joint_pos[1].item(), 70.0)

    def test_native_target_write_reads_local_state_without_updating_peer_diagnostics(self):
        class Data:
            def __init__(self, view):
                self.joint_pos = torch.tensor([[float(view.index)]])

            def update(self, dt):
                pass

        original = SimpleNamespace(
            joint_pos=torch.tensor([[50.0], [60.0]]), computed_torque=torch.tensor([[15.0], [16.0]])
        )
        asset = SimpleNamespace(_data=original, root_physx_view=SimpleNamespace(prim_paths=["0", "1"]))
        read = []

        def write():
            read.append(asset._data.joint_pos.clone())
            asset._data.computed_torque[:] = asset._data.joint_pos + 10.0

        scene = SimpleNamespace(num_envs=2, articulations={"arm": asset}, write_data_to_sim=write)
        view = SimpleNamespace(device="cpu", create_articulation_view=lambda p: SimpleNamespace(count=1, index=int(p)))
        adapter = SceneStateAdapter(scene, tensor_view=view, data_factory=Data)
        adapter.write(0)
        torch.testing.assert_close(read[0], torch.tensor([[0.0], [1.0]]))
        torch.testing.assert_close(original.computed_torque, torch.tensor([[10.0], [16.0]]))
        self.assertIs(asset._data, original)

    def test_gpu_tensor_rejected_before_read(self):
        with self.assertRaisesRegex(ValueError, "CPU tensors"):
            SceneStateAdapter(None, tensor_view=SimpleNamespace(device="cuda:0"))

    def test_event_randomness_does_not_depend_on_peer_schedule(self):
        histories = []
        outer = (torch.get_rng_state().clone(), deepcopy(np.random.get_state()), random.getstate())
        for schedule in ([0, 1] * 100, [0] * 15 + [1] * 100 + [0] * 85):
            history = [[], []]
            counts = [0, 0]

            def callback(env, ids):
                i = ids.item()
                history[i].append((counts[i], torch.rand(()).item(), np.random.rand(), random.random()))

            term = SimpleNamespace(is_global_time=False, interval_range_s=(0.008, 0.024), func=callback, params={})
            manager = SimpleNamespace(
                _mode_term_cfgs={"interval": [term]},
                num_envs=2,
                device="cpu",
                _interval_term_time_left=[torch.zeros(2)],
                _env=None,
            )
            events = SceneIntervalEvents(manager, seeds=[100, 101])
            for i in schedule:
                counts[i] += 1
                events.advance(i, 0.004)
            histories.append(history)
        self.assertEqual(histories[0], histories[1])
        self.assertTrue(torch.equal(outer[0], torch.get_rng_state()))
        np.testing.assert_array_equal(outer[1][1], np.random.get_state()[1])
        self.assertEqual(outer[2], random.getstate())

    def test_global_interval_rejected(self):
        manager = SimpleNamespace(_mode_term_cfgs={"interval": [SimpleNamespace(is_global_time=True)]})
        with self.assertRaisesRegex(ValueError, "global interval"):
            SceneIntervalEvents(manager)


class RewardIsolationTests(unittest.TestCase):
    def test_original_final_and_trigger_algorithms_only_mutate_selected_env(self):
        # Compile the unmodified upstream manager, substituting only the physics
        # predicate provider. This keeps its real final/query/score algorithms.
        import typing

        path = Path(__file__).resolve().parents[1] / "RoboDojo/env/reward_manager/reward_manager.py"
        tree = ast.parse(path.read_text())
        node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RewardManager")

        class Parser:
            def __init__(self, n):
                self.success = [True] * n
                self.calls = []

            def _check_env_success(self, i):
                return self.success[i]

            def condition(self, args):
                self.calls.append(args["env_idx"])
                return True

        scope = {
            "Func_Parser": Parser,
            "safe_deepcopy_keep_callable": deepcopy,
            "Any": typing.Any,
            "List": list,
            "Tuple": tuple,
        }
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
        manager = scope["RewardManager"](2)
        env = SimpleNamespace(
            num_envs=2,
            reward_manager=manager,
            success=[True, True],
            end_flag=[False, False],
            take_action_cnt=[0, 0],
            step_lim=5,
        )
        manager.env = env
        manager.func_parser.env = env
        condition = ("condition", {})
        manager.check([deepcopy(condition)])
        manager.final_check([deepcopy(condition)])
        manager.final_score([[deepcopy(condition)]], [40.0])
        rewards = ScopedRewardAdapter(manager)
        task = TaskAdapter(env, scoped_rewards=rewards)
        inactive = deepcopy({k: v[1] for k, v in vars(manager).items() if isinstance(v, list) and len(v) == 2})
        with patch.dict(sys.modules, {"utils.transformer": SimpleNamespace(safe_deepcopy_keep_callable=deepcopy)}):
            task.control_step_complete([0])
            task.evaluate(final_check=True, env_idx_list=[0])
        self.assertEqual(manager.func_parser.calls, [0, 0, 0])
        self.assertEqual(inactive, {k: v[1] for k, v in vars(manager).items() if k in inactive})
        self.assertNotIn("env_idx", manager.check_list[1][0][0][1])
        self.assertEqual(env.take_action_cnt, [1, 0])
        self.assertEqual(task.status().done, (True, False))
        self.assertEqual(task.status().scores, (40.0, 0.0))
        self.assertEqual(env.end_flag, [True, False])
        # A second env's check must not modify the latched first result.
        saved = task.status()
        with patch.dict(sys.modules, {"utils.transformer": SimpleNamespace(safe_deepcopy_keep_callable=deepcopy)}):
            task.control_step_complete([1])
        self.assertEqual(task.status().scores[0], saved.scores[0])

        manager = scope["RewardManager"](2)
        env = SimpleNamespace(
            num_envs=2,
            reward_manager=manager,
            success=[True, True],
            end_flag=[False, False],
            take_action_cnt=[0, 0],
            step_lim=5,
        )
        manager.env = env
        manager.final_check([deepcopy(condition)])
        task = TaskAdapter(env, scoped_rewards=ScopedRewardAdapter(manager))
        task._action_count[0] = 4
        with patch.dict(sys.modules, {"utils.transformer": SimpleNamespace(safe_deepcopy_keep_callable=deepcopy)}):
            status = task.control_step_complete([0, 1])
        self.assertEqual(status.done, (True, False))
        self.assertEqual(len(manager.final_check_list[1]), 1)


if __name__ == "__main__":
    unittest.main()
