import unittest
import numpy as np
from scipy.sparse import csr_matrix
from heat_bias.fast_area import area_metrics_sparse
from heat_bias.rules import area_metrics


class FastAreaAggregation(unittest.TestCase):
    def test_sparse_geographies_and_varying_valid_hours(self):
        rng = np.random.default_rng(745)
        valid = np.array([100, 90, 95, 100, 98, 97, 91])
        counts = np.zeros((3, 3, len(valid), 4), dtype=np.int32)
        for k in range(3):
            for r in range(3):
                for g, n in enumerate(valid):
                    counts[k, r, g] = rng.multinomial(n, [0.1, 0.2, 0.15, 0.55])
        weights = np.array([[1., 2., 3., 4., 5., 6., 7.],
                            [0., 0., 1., 0., 2., 0., 0.],
                            [0., 3., 0., 0., 0., 0., 0.]])
        fast = area_metrics_sparse(counts, valid, csr_matrix(weights / weights.sum(axis=1)[:, None]))
        for group, row in enumerate(weights):
            reference = area_metrics(counts, valid, row)
            for key in reference:
                np.testing.assert_allclose(fast[key][group], reference[key], rtol=1e-13, atol=1e-13, equal_nan=True)

    def test_zero_event_denominator(self):
        counts = np.zeros((1, 1, 2, 4), dtype=np.int32)
        counts[:, :, :, 3] = [10, 20]
        values = area_metrics_sparse(counts, np.array([10, 20]), csr_matrix([[0.4, 0.6]]))
        self.assertTrue(np.isnan(values['miss_fraction'][0, 0, 0]))
        self.assertTrue(np.isnan(values['precision'][0, 0, 0]))
        self.assertEqual(values['disagreement_all_hours'][0, 0, 0], 0.)


if __name__ == '__main__':
    unittest.main()
