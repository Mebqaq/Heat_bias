import unittest
import numpy as np
from heat_bias.spatial_summary import GridSummary


class SpatialSummaryTests(unittest.TestCase):
    def test_zero_event_year_is_missing_and_slopes_require_full_series(self):
        summary = GridSummary((1, 1, 2), [2006, 2007])


        c1 = np.array([[[[0, 1, 0, 9], [0, 5, 1, 4]]]])
        c2 = np.array([[[[0, 0, 0, 10], [1, 0, 0, 9]]]])
        summary.add(2006, c1, np.array([10, 10]))
        summary.add(2007, c2, np.array([10, 10]))
        out = summary.finish()
        self.assertEqual(out['defined_years_miss_fraction'][0, 0, 0], 1)
        self.assertTrue(np.isnan(out['trend_miss_fraction_pp_per_decade'][0, 0, 0]))
        self.assertEqual(out['annual_mean_miss_fraction'][0, 0, 1], 0.5)
        self.assertAlmostEqual(out['pooled_miss_fraction'][0, 0, 1], 5/6)
        self.assertAlmostEqual(out['annual_mean_disagreement_all_hours'][0, 0, 1], 0.3)
        self.assertAlmostEqual(out['trend_disagreement_all_hours_pp_per_decade'][0, 0, 1], -600)

    def test_incorrect_counts_and_missing_years_rejected(self):
        summary = GridSummary((1, 1, 1), [2006, 2007])
        with self.assertRaises(ValueError):
            summary.add(2006, np.array([[[[1, 1, 0, 0]]]]), np.array([3]))
        with self.assertRaises(ValueError):
            summary.finish()


if __name__ == '__main__':
    unittest.main()
