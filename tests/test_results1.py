import importlib.util
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from heat_bias import results1 as r1

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'analyze_results1.py'
SPEC = importlib.util.spec_from_file_location('analyze_results1_script', SCRIPT)
SCRIPT_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCRIPT_MODULE)


class Results1Tests(unittest.TestCase):
    def test_weighted_quantile_balanced_and_skewed(self):
        values = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        weights = np.ones(5)
        got = r1.weighted_quantile(values, weights, [0.0, 0.5, 1.0])
        np.testing.assert_allclose(got, [0.0, 2.0, 4.0])

        skewed = r1.weighted_quantile(values, np.array([10, 1, 1, 1, 1]), [0.5])
        self.assertLess(skewed[0], 2.0)
        self.assertTrue(np.isnan(
            r1.weighted_quantile([np.nan], [1.0], [0.5])[0]))

    def test_fixed_bands_use_cell_centroids(self):
        lower, upper, labels = r1.fixed_band(
            np.array([17.0, 20.0, 53.5]), 5.0, 'N', 'S')
        np.testing.assert_allclose(lower, [15.0, 20.0, 50.0])
        np.testing.assert_allclose(upper, [20.0, 25.0, 55.0])
        self.assertEqual(list(labels), ['15N-20N', '20N-25N', '50N-55N'])

    def test_heat_share_bins_respect_fixed_edges(self):
        values = np.array([0.0, 1e-4, 1.1e-4, 1e-3, 1e-2, 5e-2, 0.051, np.nan])
        got = r1.heat_share_bin(values)
        self.assertEqual(list(got), [0, 1, 2, 2, 3, 4, 5, -1])

    def test_numerator_first_ratio_differs_from_ratio_mean(self):
        numerator = np.array([0.0, 100.0])
        denominator = np.array([1.0, 100.0])
        weights = np.ones(2)
        self.assertAlmostEqual(r1.area_ratio(numerator, denominator, weights), 100 / 101)
        per_cell = np.divide(numerator, denominator)
        self.assertAlmostEqual(float(np.mean(per_cell)), 0.5)

    def test_weighted_correlations_match_equal_weight_reference(self):
        x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        y = np.array([0.0, 1.0, 4.0, 9.0, 16.0])
        reference = np.corrcoef(x, y)[0, 1]
        self.assertAlmostEqual(r1.weighted_corr(x, y), reference)
        self.assertAlmostEqual(r1.weighted_corr(x, y, np.ones(5)), reference)
        ranks = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(r1.weighted_rank_corr(x, y), 1.0)
        self.assertAlmostEqual(r1.weighted_slope(x, ranks), 1.0)

    def test_weighted_quantile_rejects_mismatched_inputs(self):
        with self.assertRaises(ValueError):
            r1.weighted_quantile(np.arange(3.0), np.ones(2), [0.5])
        with self.assertRaises(ValueError):
            r1.weighted_quantile(np.arange(3.0), np.ones(3), [1.5])

    def test_rank_correlation_ranks_only_jointly_valid_rows(self):
        x = np.array([1.0, 2.0, 3.0, 4.0])
        y = np.array([1.0, np.nan, 3.0, 4.0])
        weights = np.ones(4)
        got = r1.weighted_rank_corr(x, y, weights)
        expected = r1.weighted_rank_corr(x[[0, 2, 3]], y[[0, 2, 3]], weights[[0, 2, 3]])
        self.assertAlmostEqual(got, expected)
        self.assertAlmostEqual(got, 1.0)

    def test_band_aggregation_uses_area_weighted_cell_shares(self):

        counts = np.array([[[[[0, 9, 0, 1], [10, 0, 0, 90]]]]], dtype=np.int32)
        counts = np.repeat(counts, 2, axis=0)
        valid = np.array([[10, 100], [10, 100]], dtype=np.int32)
        cfg = dict(utci_targets_c=[35.0], temperature_thresholds_c=[35.0])
        frame = SCRIPT_MODULE.band_table(
            counts, valid, np.array([1.0, 1.0]), np.array([0, 0]),
            np.array(['0-5N', '0-5N']), np.array([0.0, 0.0]),
            np.array([5.0, 5.0]), 'test', cfg)
        row = frame.iloc[0]
        self.assertAlmostEqual(row['annual_mean_heat_share'], 0.5)
        self.assertAlmostEqual(row['annual_mean_miss_fraction'], 0.9)
        self.assertAlmostEqual(row['count_pooled_heat_share'], 19 / 110)
        self.assertAlmostEqual(row['count_pooled_miss_fraction'], 9 / 19)

    def test_zero_event_heat_bin_keeps_area_hours_and_reports_missing_ratio(self):
        counts = np.array([[[[[0, 0, 0, 100], [0, 10, 2, 88]]]]], dtype=np.int32)
        valid = np.array([[100, 100]], dtype=np.int32)
        grid = pd.DataFrame(dict(
            utci_target_c=[35.0, 35.0], temperature_threshold_c=[35.0, 35.0],
            domain_cell=[0, 1],
            annual_mean_heat_share=[0.0, 0.10],
            defined_years_miss_fraction=[0, 1],
            annual_mean_miss_fraction=[np.nan, 1.0],
            annual_mean_missed_share=[0.0, 0.10]))
        cfg = dict(utci_targets_c=[35.0], temperature_thresholds_c=[35.0])
        frame = SCRIPT_MODULE.heat_bin_table(
            counts, valid, grid, np.array([1.0, 1.0]), cfg)
        zero = frame[frame['heat_share_bin'] == '0'].iloc[0]
        self.assertEqual(zero['n_cells'], 1)
        self.assertTrue(np.isnan(zero['annual_mean_miss_fraction_defined']))
        self.assertEqual(zero['annual_mean_missed_share'], 0.0)
        self.assertEqual(zero['valid_area_hours'], 100.0)
        self.assertEqual(zero['target_area_hours'], 0.0)
        self.assertEqual(zero['nontarget_area_hours'], 100.0)


if __name__ == '__main__':
    unittest.main()
