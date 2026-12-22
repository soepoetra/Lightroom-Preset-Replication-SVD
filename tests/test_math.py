import unittest

import numpy as np

from core.features import expand_features
from core.luminance import calculate_luminance
from core.sampling import sample_corresponding
from core.svd_solver import solve_svd
from core.weighting import calculate_weights
from evaluation.metrics import calculate_mse
from evaluation import metrics
from tests.sample_data import TONAL_MATRICES, synthetic_transform
from model.weighted_transform import predict, train


class MathematicalTests(unittest.TestCase):
    def test_sampling_preserves_pairs_without_replacement_and_repeats(self):
        original = np.arange(600, dtype=np.float64).reshape(200, 3)
        target = original + 1000
        first, second = sample_corresponding(original, target, 37, 42)
        np.testing.assert_array_equal(second, first + 1000)
        self.assertEqual(len(np.unique(first[:, 0])), 37)
        repeated, _ = sample_corresponding(original, target, 37, 42)
        np.testing.assert_array_equal(first, repeated)
        other, _ = sample_corresponding(original, target, 37, 7)
        self.assertFalse(np.array_equal(first, other))

    def test_sampling_uses_all_pixels_for_small_images(self):
        original = np.arange(12).reshape(4, 3)
        selected, target = sample_corresponding(original, original + 1, 100_000)
        np.testing.assert_array_equal(selected, original)
        np.testing.assert_array_equal(target, original + 1)

    def test_luminance_known_srgb_values_and_transfer_boundary(self):
        rgb = np.array([
            [0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1],
            [0.5, 0.5, 0.5], [0.04045] * 3, [0.04046] * 3,
        ])
        expected = [0, 1, 0.2126, 0.7152, 0.0722, 0.21404114048223255,
                    0.04045 / 12.92, ((0.04046 + 0.055) / 1.055) ** 2.4]
        np.testing.assert_allclose(calculate_luminance(rgb), expected, atol=1e-14)
        random_values = calculate_luminance(np.random.default_rng(4).random((1000, 3)))
        self.assertTrue(np.all((random_values >= 0) & (random_values <= 1)))

    def test_weights_centers_intermediate_values_and_partition(self):
        actual = calculate_weights(np.array([0, 0.25, 0.5, 0.75, 1]))
        np.testing.assert_allclose(actual, [[1, 0, 0], [.5, .5, 0], [0, 1, 0], [0, .5, .5], [0, 0, 1]])
        weights = calculate_weights(np.linspace(0, 1, 10_001))
        self.assertTrue(np.all(weights >= 0))
        np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-15)

    def test_exact_feature_order_with_normalized_rgb(self):
        rgb = np.array([[100, 120, 110], [20, 80, 200]]) / 255.0
        weights = np.array([[.3, .7, 0], [.1, .2, .7]])
        expected = np.array([[30, 70, 0, 36, 84, 0, 33, 77, 0],
                             [2, 4, 14, 8, 16, 56, 20, 40, 140]]) / 255.0
        np.testing.assert_allclose(expand_features(rgb, weights), expected)

    def test_svd_known_full_rank_solution(self):
        A = np.array([[1, 0], [0, 1], [1, 1], [2, -1]], dtype=np.float32)
        expected = np.array([[2, -1, 4], [3, 5, -2]])
        X, stats = solve_svd(A, A @ expected)
        np.testing.assert_allclose(X, expected, atol=1e-13)
        self.assertEqual(X.dtype, np.float64)
        self.assertEqual(stats["rank"], 2)
        self.assertGreater(stats["tolerance"], 0)

    def test_svd_inconsistent_least_squares_example(self):
        A = np.array([[1, 0], [1, 1], [1, 2]])
        B = np.array([[1], [2], [2]])
        X, _ = solve_svd(A, B)
        np.testing.assert_allclose(X, [[7 / 6], [1 / 2]], atol=1e-14)
        np.testing.assert_allclose(A.T @ (A @ X - B), 0, atol=1e-13)

    def test_svd_rank_deficiency_returns_minimum_norm_solution(self):
        A = np.array([[1, 2], [2, 4], [3, 6]])
        B = np.array([[3], [6], [9]])
        X, stats = solve_svd(A, B)
        np.testing.assert_allclose(X, [[.6], [1.2]], atol=1e-13)
        self.assertEqual(stats["rank"], 1)

    def test_svd_underdetermined_and_zero_matrices(self):
        X, stats = solve_svd(np.array([[1, 2, 2]]), np.array([[9]]))
        np.testing.assert_allclose(X, [[1], [2], [2]], atol=1e-13)
        self.assertEqual(stats["rank"], 1)
        X, stats = solve_svd(np.zeros((4, 9)), np.ones((4, 3)))
        np.testing.assert_array_equal(X, np.zeros((9, 3)))
        self.assertEqual(stats["rank"], 0)
        self.assertEqual(stats["tolerance"], 0)

    def test_training_recovers_known_adaptive_transformation(self):
        rng = np.random.default_rng(17)
        A0 = rng.random((8000, 3))
        X, stats = train(A0, synthetic_transform(A0), sample_count=7000)
        expected_X = TONAL_MATRICES.transpose(1, 0, 2).reshape(9, 3)
        self.assertEqual(X.shape, (9, 3))
        self.assertEqual(stats["rank"], 9)
        np.testing.assert_allclose(X, expected_X, atol=1e-12)
        A1 = rng.random((1301, 3))
        generated, _ = predict(A1, X, 117)
        np.testing.assert_allclose(generated, synthetic_transform(A1), atol=1e-12)

    def test_batch_prediction_equals_full_prediction(self):
        rgb = np.random.default_rng(9).random((1003, 3))
        X = np.random.default_rng(8).random((9, 3))
        full, _ = predict(rgb, X, len(rgb))
        for batch_size in (1, 17, 100, 10_000):
            with self.subTest(batch_size=batch_size):
                batched, stats = predict(rgb, X, batch_size)
                np.testing.assert_allclose(batched, full, atol=1e-14)
                self.assertEqual(stats["predicted_pixels"], len(rgb))

    def test_black_training_image_handles_zero_rank(self):
        X, stats = train(np.zeros((8, 3)), np.ones((8, 3)))
        self.assertEqual(X.shape, (9, 3))
        self.assertEqual(stats["rank"], 0)
        np.testing.assert_array_equal(X, 0)

    def test_mse_identical_and_known_difference(self):
        first = np.array([[0, .25, .5], [1, .75, .5]])
        self.assertEqual(calculate_mse(first, first), 0)
        self.assertEqual(calculate_mse(np.zeros((2, 3)), np.ones((2, 3))), 1)
        changed = first.copy()
        changed[-1, -1] += .25
        self.assertAlmostEqual(calculate_mse(changed, first), .25 ** 2 / 6)

    def test_mse_evaluates_beyond_one_block(self):
        first = np.zeros((100_001, 3))
        second = first.copy()
        second[-1] = 1
        self.assertAlmostEqual(calculate_mse(first, second), 1 / 100_001)

    def test_invalid_mathematical_inputs(self):
        for invalid in (-0.1, 1.1, np.nan, np.inf):
            with self.subTest(value=invalid):
                with self.assertRaises(ValueError):
                    calculate_luminance(np.full((2, 3), invalid))
                with self.assertRaises(ValueError):
                    calculate_weights(np.array([invalid]))
                with self.assertRaises(ValueError):
                    calculate_mse(np.full((2, 3), invalid), np.zeros((2, 3)))
        with self.assertRaises(ValueError):
            solve_svd(np.zeros((0, 9)), np.zeros((0, 3)))
        with self.assertRaises(ValueError):
            predict(np.zeros((2, 3)), np.zeros((9, 3)), 0)


class EvaluationTests(unittest.TestCase):
    def test_identical_images_have_zero_mean_delta_e(self):
        rgb = np.random.default_rng(12).random((4, 7, 3))
        self.assertAlmostEqual(metrics.calculate_mean_delta_e(rgb, rgb, batch_size=5), 0, places=12)

    def test_delta_e_black_white_is_approximately_100_and_uses_all_pixels(self):
        black = np.zeros((100_001, 3))
        reference = black.copy()
        reference[-1] = 1
        actual = metrics.calculate_mean_delta_e(black, reference, batch_size=10_000)
        self.assertAlmostEqual(actual, 100 / 100_001, delta=1e-8)

    def test_mean_delta_e_matches_established_cie76_and_batch_sizes(self):
        from skimage.color import deltaE_cie76, rgb2lab
        first = np.random.default_rng(3).random((19, 3))
        second = np.random.default_rng(7).random((19, 3))
        expected = float(np.mean(deltaE_cie76(
            rgb2lab(first, illuminant="D65", observer="2"),
            rgb2lab(second, illuminant="D65", observer="2"),
        )))
        for batch_size in (1, 7, 100):
            with self.subTest(batch_size=batch_size):
                self.assertAlmostEqual(
                    metrics.calculate_mean_delta_e(first, second, batch_size), expected, places=12,
                )

    def test_luminance_extremes_and_gray_are_grouped_from_original_image(self):
        original = np.array([[0, 0, 0], [1, 1, 1], [.5, .5, .5]])
        predicted = np.array([[0, 0, 0], [.3, .6, .9], [1, 1, 1]])
        reference = np.zeros((3, 3))
        bins = metrics.calculate_luminance_mse(original, predicted, reference, batch_size=2)
        self.assertEqual(len(bins["mse"]), 100)
        self.assertEqual(bins["pixel_count"].sum(), 3)
        np.testing.assert_array_equal(np.flatnonzero(bins["pixel_count"]), [0, 21, 99])
        np.testing.assert_allclose(bins["mse"][[0, 21, 99]], [0, 1, .42])
        self.assertTrue(np.isnan(bins["mse"][bins["pixel_count"] == 0]).all())
        np.testing.assert_allclose(bins["bin_upper"] - bins["bin_lower"], .01)
        self.assertEqual(bins["bin_lower"][0], 0)
        self.assertEqual(bins["bin_upper"][-1], 1)

    def test_luminance_bins_weighted_mse_equals_overall_mse_for_all_pixels(self):
        rng = np.random.default_rng(42)
        original = rng.random((100_003, 3))
        predicted = rng.random((100_003, 3))
        reference = rng.random((100_003, 3))
        bins = metrics.calculate_luminance_mse(original, predicted, reference, batch_size=10_000)
        counts = bins["pixel_count"]
        self.assertEqual(counts.sum(), len(original))
        occupied = counts > 0
        weighted_mse = np.sum(counts[occupied] * bins["mse"][occupied]) / counts.sum()
        self.assertAlmostEqual(weighted_mse, calculate_mse(predicted, reference), places=14)

    def test_luminance_analysis_uses_every_pixel_across_batches(self):
        original = np.zeros((100_001, 3))
        predicted = np.zeros_like(original)
        reference = np.zeros_like(original)
        original[-1] = 1
        reference[-1] = 1
        bins = metrics.calculate_luminance_mse(original, predicted, reference)
        self.assertEqual(bins["pixel_count"][0], 100_000)
        self.assertEqual(bins["pixel_count"][-1], 1)
        self.assertEqual(bins["mse"][0], 0)
        self.assertEqual(bins["mse"][-1], 1)

    def test_evaluation_rejects_invalid_values_shapes_and_batch_sizes(self):
        valid = np.zeros((2, 3))
        for bad in (-.1, 1.1, np.nan, np.inf):
            with self.subTest(value=bad):
                invalid = np.full((2, 3), bad)
                with self.assertRaises(ValueError):
                    metrics.calculate_mean_delta_e(invalid, valid)
                with self.assertRaises(ValueError):
                    metrics.calculate_luminance_mse(invalid, valid, valid)
                with self.assertRaises(ValueError):
                    metrics.calculate_luminance_mse(valid, invalid, valid)
        for batch_size in (0, -1):
            with self.assertRaises(ValueError):
                metrics.calculate_mean_delta_e(valid, valid, batch_size)
            with self.assertRaises(ValueError):
                metrics.calculate_luminance_mse(valid, valid, valid, batch_size)
        with self.assertRaises(ValueError):
            metrics.calculate_luminance_mse(np.zeros((1, 3)), valid, valid)
        with self.assertRaises(ValueError):
            metrics.calculate_mean_delta_e(np.zeros((0, 3)), np.zeros((0, 3)))


if __name__ == "__main__":
    unittest.main()
