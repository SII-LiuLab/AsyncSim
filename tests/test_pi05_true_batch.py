import ast
from pathlib import Path
import unittest
from types import SimpleNamespace

import numpy as np

from tests.pi05_batch_fixture import make_adapter, observation


class Pi05BatchTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.policy = SimpleNamespace(infer=self.infer, _is_pytorch_model=False, _rng=17)
        self.model = make_adapter(self.policy)
        self.model.update_obs_batch([observation(i) for i in (2, 5, 9, 12)])

    def infer(self, obs, **kwargs):
        self.calls.append((obs, kwargs))
        self.policy._rng += 1
        state = obs["state"]
        actions = np.repeat(state[..., None, :], 3, axis=-2)
        return {"actions": actions + kwargs.get("noise", 0)}

    def test_partial_and_reordered_batches_are_one_model_call(self):
        for ids in ([12, 2, 9, 5], [9, 2, 5], [5, 12], [9]):
            with self.subTest(ids=ids):
                self.calls.clear()
                outputs = self.model.get_action_batch(ids)
                self.assertEqual(len(self.calls), 1)
                for env_id, output in zip(ids, outputs):
                    np.testing.assert_array_equal(output, np.full((3, 4), env_id))
                obs, kwargs = self.calls[0]
                self.assertEqual(kwargs["num_steps"], 10)
                if len(ids) > 1:
                    self.assertEqual(obs["prompt"], [f"task {i}" for i in ids])
                    self.assertEqual(obs["images"]["cam_high"].shape, (len(ids), 3, 8, 8))

    def test_explicit_per_env_noise_matches_independent_calls(self):
        noise = np.random.default_rng(0).standard_normal((4, 3, 4)).astype(np.float32)
        batched = self.model.get_action_batch(noise=noise)
        singles = [self.model.get_action_batch([env_id], noise=noise[i])[0]
                   for i, env_id in enumerate((2, 5, 9, 12))]
        np.testing.assert_array_equal(batched, singles)

    def test_bad_mapping_and_noise_fail_before_inference(self):
        for ids in ([2, 2], [3]):
            with self.assertRaises(ValueError):
                self.model.get_action_batch(ids)
        with self.assertRaises(ValueError):
            self.model.get_action_batch(noise=np.zeros((3, 4)))
        with self.assertRaises(ValueError):
            self.model.update_obs_batch([observation(2), observation(2)])
        self.assertEqual(self.calls, [])
        self.assertEqual(self.model.get_action_batch([]), [])

    def test_warmup_restores_observation_and_rng_even_on_failure(self):
        window = self.model.observation_window
        self.model.warmup([observation(0)], [1, 2, 3, 4])
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(self.policy._rng, 17)
        self.assertIs(self.model.observation_window, window)
        self.assertEqual(self.model._latest_env_idx_list, [2, 5, 9, 12])
        def broken(*args, **kwargs):
            self.policy._rng = 99
            raise RuntimeError("GPU failure")
        self.policy.infer = broken
        with self.assertRaises(RuntimeError):
            self.model.warmup([observation(0)], [4])
        self.assertEqual(self.policy._rng, 17)
        self.assertIs(self.model.observation_window, window)

    def test_bad_output_does_not_fall_back_to_serial(self):
        self.policy.infer = lambda *a, **k: {"actions": np.zeros((3, 4))}
        with self.assertRaisesRegex(ValueError, "shape"):
            self.model.get_action_batch()
        self.policy.infer = lambda *a, **k: {"actions": np.full((4, 3, 4), np.nan)}
        with self.assertRaisesRegex(ValueError, "non-finite"):
            self.model.get_action_batch()

    def test_yam_images_and_masks_keep_batch_dimension_including_size_three(self):
        try:
            import einops
        except ImportError:
            self.skipTest("YAM transform test needs the policy environment's einops")
        path = Path(__file__).resolve().parents[1] / "manimux/XPolicyLab/policy/Pi_05/openpi/src/openpi/policies/yam_policy.py"
        tree = ast.parse(path.read_text())
        parse_image = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_parse_image")
        inputs = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "YamInputs")
        call = next(n for n in inputs.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
        namespace = {"np": np, "einops": einops}
        exec(compile(ast.Module(body=[parse_image, call], type_ignores=[]), str(path), "exec"), namespace)
        for size in (1, 2, 3, 4):
            images = np.arange(size*3*8*8).reshape(size, 3, 8, 8).astype(np.uint8)
            expected = images.transpose(0, 2, 3, 1)
            for value in (images, expected):
                data = {"observation/state": np.zeros((size, 14)),
                        **{k: value for k in ("observation/image", "observation/left_wrist", "observation/right_wrist")}}
                result = namespace["__call__"](None, data)
                np.testing.assert_array_equal(result["image"]["base_0_rgb"], expected)
                np.testing.assert_array_equal(result["image_mask"]["base_0_rgb"], np.ones(size, dtype=bool))


if __name__ == "__main__":
    unittest.main()
