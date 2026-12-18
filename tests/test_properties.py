"""Checks of the properties the study relies on. Runs on the CPU in a few seconds:

    python -m unittest discover tests
"""

# AI use: Claude (Anthropic) has been used as sparring partner for code inspiration. See the AI appendix of the report.
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import data  # noqa: E402
import evaluate  # noqa: E402
import models  # noqa: E402


def relative_error(a, b):
    """Largest absolute difference relative to the largest value of b."""
    return ((a - b).abs().max() / b.abs().max()).item()


class TestInvariance(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.rand(16, 3, 32, 32, dtype=torch.float64)

    def model(self, variant):
        model = models.build(variant, 3).double()
        if "bn" in variant:  # give batch normalization non-trivial running statistics
            model.train()
            for _ in range(3):
                model(torch.rand(32, 3, 32, 32, dtype=torch.float64))
        return model.eval()

    @torch.no_grad()
    def test_seqsi_variants_are_scale_equivariant_and_shift_invariant(self):
        for variant in ("seqsi", "seqsi_aug", "seqsi_shallow", "seqsi_deep"):
            model = self.model(variant)
            z = model(self.x)
            self.assertLess(relative_error(model(0.3 * self.x + 0.7), 0.3 * z), 1e-12, variant)

    @torch.no_grad()
    def test_each_constraint_gives_one_property(self):
        scale_only, shift_only = self.model("scale_only"), self.model("shift_only")
        self.assertLess(relative_error(scale_only(2.5 * self.x), 2.5 * scale_only(self.x)), 1e-12)
        self.assertGreater(relative_error(scale_only(self.x + 0.5), scale_only(self.x)), 1e-3)
        self.assertLess(relative_error(shift_only(self.x + 0.5), shift_only(self.x)), 1e-12)

    @torch.no_grad()
    def test_batch_norm_keeps_shift_invariance_but_breaks_scale_equivariance(self):
        model = self.model("seqsi_bn")
        z = model(self.x)
        self.assertLess(relative_error(model(self.x - 0.4), z), 1e-12)
        self.assertGreater(relative_error(model(2.0 * self.x), 2.0 * z), 1e-3)

    @torch.no_grad()
    def test_standardization_removes_global_affine_changes(self):
        model = self.model("standard_std")
        self.assertLess(relative_error(model(1.7 * self.x - 0.3), model(self.x)), 1e-10)


class TestData(unittest.TestCase):
    def test_crop_flip_keeps_shape_and_values(self):
        x = torch.rand(8, 3, 32, 32)
        out = data.random_crop_flip(x)
        self.assertEqual(out.shape, x.shape)
        self.assertLessEqual(out.max().item(), x.max().item())

    def test_intensity_augmentation_is_global_affine(self):
        x = torch.rand(4, 3, 8, 8)
        out = data.random_intensity(x, *data.INTENSITY_RANGES["narrow"])
        # an affine map per image: out = a*x + b, so a fitted line explains it exactly
        for i in range(4):
            a = ((out[i] - out[i].mean()) * (x[i] - x[i].mean())).sum() / ((x[i] - x[i].mean()) ** 2).sum()
            self.assertTrue(0.7 <= a.item() <= 1.3)
            self.assertLess((out[i] - a * x[i]).std().item(), 1e-5)


class TestMetrics(unittest.TestCase):
    def test_ece_is_zero_when_confidence_matches_accuracy(self):
        confidence = torch.full((100,), 0.8)
        correct = torch.tensor([1.0] * 80 + [0.0] * 20)
        self.assertAlmostEqual(evaluate.expected_calibration_error(confidence, correct), 0.0, places=6)

    def test_ece_of_overconfident_predictions(self):
        confidence = torch.full((100,), 0.9)
        correct = torch.tensor([1.0] * 60 + [0.0] * 40)
        self.assertAlmostEqual(evaluate.expected_calibration_error(confidence, correct), 0.3, places=6)


if __name__ == "__main__":
    unittest.main()
