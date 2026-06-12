from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from uav_ablation.box_math import (
    adaptive_nwd_weight,
    normalized_wasserstein_loss,
    scaled_nwd_constant,
)
from uav_ablation.config import list_experiments, load_manifest
from uav_ablation.modules import DSConv, WeightedAdd


class ModuleTests(unittest.TestCase):
    def test_weighted_add_starts_as_equal_fusion(self) -> None:
        fusion = WeightedAdd(2, epsilon=0.0)
        first = torch.ones(1, 4, 8, 8)
        second = torch.full_like(first, 3.0)
        output = fusion([first, second])
        self.assertTrue(torch.allclose(output, torch.full_like(output, 2.0)))

    def test_dsconv_shape(self) -> None:
        layer = DSConv(16, 32, kernel_size=3, stride=2)
        output = layer(torch.randn(2, 16, 20, 20))
        self.assertEqual(tuple(output.shape), (2, 32, 10, 10))


class LossMathTests(unittest.TestCase):
    def test_nwd_is_near_zero_for_identical_boxes(self) -> None:
        boxes = torch.tensor([[0.0, 0.0, 8.0, 8.0]])
        loss = normalized_wasserstein_loss(boxes, boxes, constant=12.8)
        self.assertLess(float(loss.item()), 1e-3)

    def test_smaller_target_gets_higher_nwd_weight(self) -> None:
        sizes = torch.tensor([0.01, 0.10])
        weights = adaptive_nwd_weight(sizes, tau=0.025, k=8.0)
        self.assertGreater(float(weights[0]), float(weights[1]))

    def test_nwd_ratio_scales_with_image_resolution(self) -> None:
        constant_640 = scaled_nwd_constant(torch.tensor(640.0 * 640.0), 0.02)
        constant_960 = scaled_nwd_constant(torch.tensor(960.0 * 960.0), 0.02)
        self.assertAlmostEqual(float(constant_640), 12.8, places=4)
        self.assertAlmostEqual(float(constant_960), 19.2, places=4)


class ManifestTests(unittest.TestCase):
    def test_core_group_contains_proposed_and_baselines(self) -> None:
        manifest = load_manifest("configs/experiments.yaml")
        names = {item["name"] for item in list_experiments(manifest, group="core")}
        self.assertIn("a00_p3_ciou", names)
        self.assertIn("a01_p2_ciou", names)
        self.assertIn("a07_proposed", names)


if __name__ == "__main__":
    unittest.main()
