import itertools
import unittest
import numpy as np
from heat_bias.change_decomposition import decompose, period_shares


def states(p, m, f):
    return np.array([p * (1 - m), p * m, (1 - p) * f, (1 - p) * (1 - f)])


class ChangeDecompositionTests(unittest.TestCase):
    def test_midpoint_matches_independent_six_replacement_orders(self):
        old, new = [0.1, 0.9, 0.01], [0.3, 0.6, 0.03]
        parts = []
        for order in itertools.permutations(range(3)):
            x = old.copy()
            contributions = np.zeros(3)
            for index in order:
                before = x[0] * x[1] + (1 - x[0]) * x[2]
                x[index] = new[index]
                after = x[0] * x[1] + (1 - x[0]) * x[2]
                contributions[index] = after - before
            parts.append(contributions)
        expected = np.mean(parts, axis=0)
        got = decompose(states(*old)[None], states(*new)[None])
        np.testing.assert_allclose([got[key][0] for key in
            ['heat_frequency_component', 'miss_fraction_component', 'false_positive_rate_component']], expected, atol=1e-15)

    def test_pure_factor_changes(self):
        baseline = [0.1, 0.8, 0.01]
        keys = ['heat_frequency_component', 'miss_fraction_component', 'false_positive_rate_component']
        for i, value in enumerate([0.2, 0.6, 0.04]):
            changed = baseline.copy()
            changed[i] = value
            result = decompose(states(*baseline)[None], states(*changed)[None])
            for j, key in enumerate(keys):
                self.assertAlmostEqual(result[key][0], result['delta_disagreement'][0] if i == j else 0)

    def test_target_appearance_keeps_undefined_rate_and_separate_support_term(self):
        result = decompose(states(0, 0, .02)[None], states(.1, .7, .03)[None])
        self.assertTrue(np.isnan(result['early_miss_fraction'][0]))
        self.assertEqual(result['target_support_change'][0], 1)
        self.assertAlmostEqual(result['target_support_component'][0], .07)
        self.assertEqual(result['miss_fraction_component'][0], 0)
        self.assertFalse(result['miss_fraction_comparable'][0])
        self.assertAlmostEqual(result['additivity_residual'][0], 0)

    def test_no_heat_in_either_period_retains_false_positive_change(self):
        got = decompose(states(0, 0, .01)[None], states(0, 0, .02)[None])
        self.assertTrue(np.isnan(got['late_miss_fraction'][0]))
        self.assertAlmostEqual(got['false_positive_rate_component'][0], .01)
        self.assertEqual(got['target_support_component'][0], 0)

    def test_reversing_periods_reverses_every_component(self):
        rng = np.random.default_rng(1734)
        a, b = rng.dirichlet(np.ones(4), 1000), rng.dirichlet(np.ones(4), 1000)
        a[0] = states(0, 0, .02)
        b[1] = states(0, 0, .02)
        forward, reverse = decompose(a, b), decompose(b, a)
        for key in ['delta_disagreement', 'heat_frequency_component', 'miss_fraction_component',
                    'false_positive_rate_component', 'target_support_component']:
            np.testing.assert_allclose(forward[key], -reverse[key], rtol=0, atol=1e-15)

    def test_fixed_area_aggregation_preserves_additivity(self):
        a = np.array([states(.1, .9, .02), states(.01, .3, .01), states(0, 0, .01)])
        b = np.array([states(.2, .8, .03), states(.04, .5, .02), states(.001, 1, .01)])
        weights = np.array([.7, .2, .1])
        got = decompose(a, b)
        total = sum(weights @ got[k] for k in ['heat_frequency_component', 'miss_fraction_component', 'false_positive_rate_component'])
        self.assertAlmostEqual(total, weights @ ((b[:, 1] + b[:, 2]) - (a[:, 1] + a[:, 2])))

    def test_equal_year_share_average_differs_from_pooled_hours(self):
        counts = np.array([[[1, 1, 0, 8]], [[1, 4, 0, 15]]])
        valid = np.array([[10], [20]])
        got = period_shares(counts, valid)
        np.testing.assert_allclose(got, [[.075, .15, 0, .775]])
        self.assertNotAlmostEqual(got[0, 1], 5 / 30)

    def test_invalid_counts_or_proportions_are_rejected(self):
        with self.assertRaises(ValueError):
            period_shares(np.array([[[0, 1, 0, 1]]]), np.array([[3]]))
        with self.assertRaises(ValueError):
            decompose(np.array([[0, .5, .5, .1]]), np.array([[0, .5, .5, 0]]))
        with self.assertRaises(ValueError):
            decompose(np.array([[.5, .5, 0, 0]]), np.array([[0, .5, .5, 0]]))


if __name__ == '__main__':
    unittest.main()
