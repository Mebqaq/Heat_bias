import unittest
import numpy as np
import pandas as pd
from heat_bias.fast_counts import classify_periods


class FastPeriodCounts(unittest.TestCase):
    def test_random_and_threshold_edges_against_direct_counts(self):
        rng = np.random.default_rng(1037)
        times = pd.date_range('2024-01-01', '2025-01-01', freq='h', inclusive='left')
        shape = (len(times), 7)
        temperature = rng.normal(30, 8, size=shape)
        utci = rng.normal(32, 9, size=shape)
        temperature[0, :3] = [32, 35, 38]
        utci[1, :3] = [32, 35, 38]
        temperature[20:50, 3] = np.nan
        utci[45:70, 4] = np.nan
        targets = [32., 35., 38.]
        thresholds = [32., 35., 38.]
        result, valid = classify_periods(temperature, utci, times.month, targets, thresholds)
        periods = [np.ones(len(times), bool)] + [times.month == m for m in range(1, 13)] + [times.hour == h for h in range(24)]
        joint = np.isfinite(temperature) & np.isfinite(utci)
        for p, select in enumerate(periods):
            np.testing.assert_array_equal(valid[p], joint[select].sum(axis=0))
            for k, target in enumerate(targets):
                for r, threshold in enumerate(thresholds):
                    heat = utci >= target
                    hot = temperature >= threshold
                    direct = np.stack([np.sum((joint & hot & heat)[select], axis=0),
                                       np.sum((joint & ~hot & heat)[select], axis=0),
                                       np.sum((joint & hot & ~heat)[select], axis=0),
                                       np.sum((joint & ~hot & ~heat)[select], axis=0)], axis=-1)
                    np.testing.assert_array_equal(result[k, r, p], direct)


if __name__ == '__main__':
    unittest.main()
