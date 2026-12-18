"""Checks of the evaluation pipeline, training determinism and the statistics. Runs on the CPU:

    python -m unittest discover tests
"""

# AI use: Claude (Anthropic) has been used as sparring partner for code inspiration. See the AI appendix of the report.
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze  # noqa: E402
import corruptions  # noqa: E402
import train  # noqa: E402


class TestCorruptions(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.rand(6, 3, 16, 16)

    def test_condition_names_are_unique_and_complete(self):
        names = [c[0] for c in corruptions.conditions("cifar10")]
        self.assertEqual(len(names), len(set(names)))
        self.assertEqual(len(names), 48)  # 1 clean + 24 sweeps + 10 paper conditions + 13 non-affine

    def test_every_model_sees_identical_images(self):
        for name, _, _, _, function in corruptions.conditions("cifar10"):
            if name.startswith("jpeg"):
                continue  # deterministic, but slow
            first = function(self.x, corruptions.generator("cifar10", name))
            second = function(self.x, corruptions.generator("cifar10", name))
            self.assertTrue(torch.equal(first, second), name)

    def test_sweeps_are_exact_affine_maps_and_clipping_stays_in_range(self):
        by_name = {c[0]: c[4] for c in corruptions.conditions("cifar10")}
        self.assertTrue(torch.allclose(by_name["affine_shift_+0.4"](self.x, None), self.x + 0.4))
        self.assertTrue(torch.allclose(by_name["affine_scale_2"](self.x, None), 2 * self.x))
        clipped = by_name["clipped_scale_4"](self.x, None)
        self.assertGreaterEqual(clipped.min().item(), 0.0)
        self.assertLessEqual(clipped.max().item(), 1.0)

    def test_linear_ramp_with_equal_end_points_is_global_affine(self):
        g = torch.Generator().manual_seed(1)
        out = corruptions.linear_ramp(self.x, (0.5, 0.5), (0.2, 0.2), g)
        self.assertTrue(torch.allclose(out, 0.5 * self.x + 0.2, atol=1e-6))


class TestTraining(unittest.TestCase):
    def test_training_is_deterministic_for_a_fixed_seed(self):
        g = torch.Generator().manual_seed(0)
        splits = {"train": (torch.rand(256, 1, 28, 28, generator=g), torch.randint(0, 10, (256,), generator=g)),
                  "val": (torch.rand(64, 1, 28, 28, generator=g), torch.randint(0, 10, (64,), generator=g))}
        runs = [train.train_run("fashion_mnist", "seqsi", 5, splits, "cpu", epochs=2) for _ in range(2)]
        (state_a, epoch_a, history_a), (state_b, epoch_b, history_b) = runs
        self.assertEqual(history_a, history_b)
        self.assertEqual(epoch_a, epoch_b)
        for key in state_a:
            self.assertTrue(torch.equal(state_a[key], state_b[key]), key)


class TestStatistics(unittest.TestCase):
    def test_holm_matches_hand_computed_values(self):
        adjusted = analyze.holm(np.array([0.01, 0.04, 0.03]))
        np.testing.assert_allclose(adjusted, [0.03, 0.06, 0.06])

    def test_sign_flip_has_smallest_p_value_0_0625_with_five_pairs(self):
        self.assertAlmostEqual(analyze.sign_flip_p([1.0, 2.0, 1.5, 0.5, 3.0]), 2 / 32)
        self.assertEqual(analyze.sign_flip_p([0.0] * 5), 1.0)

    def test_mean_ci_is_the_t_interval(self):
        sample = [0.71, 0.74, 0.70, 0.76, 0.73]
        mean, half = analyze.mean_ci(sample)
        low, high = stats.t.interval(0.95, len(sample) - 1, loc=np.mean(sample), scale=stats.sem(sample))
        self.assertAlmostEqual(mean - half, low)
        self.assertAlmostEqual(mean + half, high)

    def test_endpoint_weights_families_equally(self):
        # Two shift levels at accuracy 0.2 and one scale level at 0.8: family-balanced mean is 0.5, not 0.4.
        info = {("d", "s1"): ("affine", "shift", 1.0), ("d", "s2"): ("affine", "shift", 2.0),
                ("d", "k1"): ("affine", "scale", 1.0)}
        values = {("d", "v", "s1", "accuracy"): {5: 0.2}, ("d", "v", "s2", "accuracy"): {5: 0.2},
                  ("d", "v", "k1", "accuracy"): {5: 0.8}}
        self.assertAlmostEqual(analyze.endpoint(values, info, "d", "v", "affine", 5), 0.5)


if __name__ == "__main__":
    unittest.main()