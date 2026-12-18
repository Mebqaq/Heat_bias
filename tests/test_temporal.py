import unittest
import numpy as np
from heat_bias.temporal import Spells, solar_rebin


def reference(heat, hit, valid):
    complete = []
    censored = []
    for c in range(heat.shape[1]):
        i = 0
        while i < len(heat):
            if not heat[i,c]:
                i += 1
                continue
            start = i
            while i < len(heat) and heat[i,c]:
                i += 1
            seen = np.flatnonzero(hit[start:i,c])
            left = start == 0 or not valid[start-1,c]
            right = i == len(heat) or not valid[i,c]
            row = (c, i-start, len(seen), int(seen[0]) if len(seen) else -1,
                   int(seen[-1]) if len(seen) else -1,
                   int(np.count_nonzero(np.diff(np.r_[False, hit[start:i,c], False].astype(int))==1)), left, right)
            (censored if left or right else complete).append(row)
    return complete, censored


class TemporalTests(unittest.TestCase):
    def test_random_against_independent_scalar_reference(self):
        rng = np.random.default_rng(7731)
        for seed in range(20):
            valid = rng.random((101, 7)) > .06
            heat = (rng.random((101, 7)) > .35) & valid
            hit = heat & (rng.random((101, 7)) > .5)
            complete, censored = reference(heat, hit, valid)
            expected = Spells(np.arange(1,8))
            if complete:
                expected._finish(*[np.array(a) for a in zip(*complete)])
            if censored:
                expected._finish(*[np.array(a) for a in zip(*censored)])
            actual = Spells(np.arange(1,8))
            for s,e in [(0,1),(1,5),(5,30),(30,31),(31,79),(79,101)]:
                actual.feed(heat[s:e], hit[s:e], valid[s:e], np.arange(s,e))
            actual.finish()
            np.testing.assert_array_equal(actual.stats,expected.stats)
            np.testing.assert_array_equal(actual.censored,expected.censored)
            np.testing.assert_array_equal(actual.all_heat,heat.sum(axis=0))
            np.testing.assert_array_equal(actual.all_hits,hit.sum(axis=0))
            self.assertEqual(set(actual.hist),set(expected.hist))
            for k in actual.hist:
                n=max(len(actual.hist[k]),len(expected.hist[k]))
                a=np.pad(actual.hist[k],(0,n-len(actual.hist[k])))
                b=np.pad(expected.hist[k],(0,n-len(expected.hist[k])))
                np.testing.assert_array_equal(a,b)

    def test_solar_conservation_and_direction(self):
        a=np.zeros((24,3,4)); a[12,:,:]=1
        b=solar_rebin(a,np.array([90,112.5,135]))
        np.testing.assert_array_equal(b.sum(axis=0),a.sum(axis=0))
        self.assertEqual(b[10,0,0],1)
        self.assertEqual(b[11,1,0],.5)
        self.assertEqual(b[12,1,0],.5)
        self.assertEqual(b[13,2,0],1)

    def test_nonconsecutive_clock_rejected(self):
        s=Spells([1])
        with self.assertRaises(ValueError):
            s.feed(np.zeros((2,1),bool),np.zeros((2,1),bool),np.ones((2,1),bool),[0,2])


if __name__ == '__main__':
    unittest.main()
