"""验证 fork 原版 XR1 的原生动作、RTC 梯度引导和缓存重置。"""

from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "manimux"))
sys.path.insert(0, str(ROOT / "manimux/XPolicyLab/policy/Xiaomi_Robotics_1/xiaomi_robotics_1/xr1"))
if not all(find_spec(name) for name in ("torch", "liger_kernel", "transformers")):
    raise unittest.SkipTest("需要 XR1 专用 uv 推理环境")

import torch
from XPolicyLab.policy.Xiaomi_Robotics_1.model import Model
from mibot.models.VLA.xr1 import xr1


class XR1CheckpointTests(unittest.TestCase):
    def test_native_output_preserves_delta_grippers_and_horizon(self):
        model = object.__new__(Model)
        model.output_format, model.action_length = "packed_ee_delta", 30
        raw = np.zeros((1, 30, 60), dtype=np.float32)
        raw[:, :, 6], raw[:, :, 14] = .2, -.3
        model._build_batch = lambda _: {}
        model._run_inference_batch = lambda _, sampling=None: raw.copy()
        output = model._predict_action_chunks([{}])[0]
        np.testing.assert_array_equal(output, raw[0])
        self.assertEqual(output.shape, (30, 60))

    def test_rtc_guidance_reduces_prefix_error_without_changing_suffix(self):
        sampler = xr1.__new__(xr1)
        torch.nn.Module.__init__(sampler)
        sampler.num_steps = 5
        sampler.dit_forward = lambda action, timestep, **kwargs: torch.zeros_like(action)
        noise = torch.ones(1, 30, 60)
        condition = torch.zeros_like(noise)
        baseline = sampler._generate(noise, {})
        with sampler.rtc_condition(condition, torch.zeros(1, 30), beta=5):
            torch.testing.assert_close(sampler._generate(noise, {}), baseline)
        weights = torch.zeros(1, 30)
        weights[:, :4] = 1
        with sampler.rtc_condition(condition, weights, beta=5):
            guided = sampler._generate(noise, {})
        self.assertLess(guided[:, :4].square().mean().item(), baseline[:, :4].square().mean().item())
        torch.testing.assert_close(guided[:, 4:], baseline[:, 4:])
        self.assertIsNone(sampler._rtc_condition)

    def test_reset_clears_observations(self):
        model = object.__new__(Model)
        model._encoded_obs_list = [object()]
        model.reset()
        self.assertEqual(model._encoded_obs_list, [])


if __name__ == "__main__":
    unittest.main()
