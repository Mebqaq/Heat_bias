import unittest
import numpy as np
from heat_bias.rules import confusion_counts, rule_definitions, area_metrics
from heat_bias.sources import to_celsius


class ScientificRules(unittest.TestCase):
    def test_four_states_threshold_equality_and_missing(self):
        counts = confusion_counts([35,34,36,20,np.nan,40],[32,33,20,15,40,np.nan],32,[35])
        np.testing.assert_array_equal(counts,[[1,1,1,1]])

    def test_sorted_counts_against_independent_boolean_calculation(self):
        rng=np.random.default_rng(81)
        t=rng.integers(15,41,160).astype(float)
        u=t+rng.normal(0,5,len(t))
        t[3]=np.nan;u[8]=np.nan
        thresholds=np.r_[19.5,20,25,30,35,40,41]
        actual=confusion_counts(t,u,32,thresholds)
        reference=[]
        for threshold in thresholds:
            row=[0,0,0,0]
            for x,y in zip(t,u):
                if not np.isfinite(x+y):continue
                index=0 if x>=threshold and y>=32 else 1 if y>=32 else 2 if x>=threshold else 3
                row[index]+=1
            reference.append(row)
        np.testing.assert_array_equal(actual,reference)
        self.assertTrue(np.all(np.diff(actual[:,1])>=0))
        self.assertTrue(np.all(np.diff(actual[:,2])<=0))

    def test_nine_groups_and_target_nesting(self):
        t=np.array([31,32,34,35,37,38,40]*7,dtype=float)
        u=np.repeat(np.array([31,32,34,35,37,38,40],dtype=float),7)
        thresholds,definitions=rule_definitions({'temperature_thresholds_c':[32,35,38]})
        self.assertEqual(len(definitions),3)
        counts=np.stack([confusion_counts(t,u,c,thresholds) for c in (32,35,38)])
        for k in range(3):
            self.assertTrue(np.all(np.diff(counts[k,:,0])<=0))
            self.assertTrue(np.all(np.diff(counts[k,:,1])>=0))
            self.assertTrue(np.all(np.diff(counts[k,:,2])<=0))
        for r in range(3):
            self.assertTrue(np.all(np.diff(counts[:,r,0])<=0))
            self.assertTrue(np.all(np.diff(counts[:,r,1])<=0))
            self.assertTrue(np.all(np.diff(counts[:,r,2])>=0))
        np.testing.assert_array_equal(counts.sum(axis=-1),np.full((3,3),49))

    def test_area_aggregation_respects_cell_valid_denominators(self):
        counts=np.array([[1,1,1,1],[0,1,0,1]])
        actual=area_metrics(counts,[4,2],[3,1])
        self.assertAlmostEqual(actual['missed_share'],0.3125)
        self.assertAlmostEqual(actual['heat_share'],0.5)
        self.assertAlmostEqual(actual['miss_fraction'],0.625)
        self.assertAlmostEqual(actual['false_positive_rate'],0.375)
        self.assertAlmostEqual(actual['precision'],0.5)
        self.assertAlmostEqual(actual['disagreement_all_hours'],0.5)
        self.assertAlmostEqual(actual['disagreement_union'],0.5/0.6875)

    def test_combined_denominators_and_class_imbalance(self):
        result=area_metrics(np.array([[5,5,1,89]]),[100],[1])
        self.assertAlmostEqual(result['miss_fraction'],0.5)
        self.assertAlmostEqual(result['false_positive_rate'],1/90)
        self.assertAlmostEqual(result['disagreement_all_hours'],0.06)
        self.assertAlmostEqual(result['disagreement_union'],6/11)
        self.assertAlmostEqual(result['disagreement_all_hours'],result['missed_share']+result['false_share'])

    def test_zero_denominator_remains_missing(self):
        result=area_metrics(np.array([[0,0,0,10]]),[10],[1])
        self.assertTrue(np.isnan(result['miss_fraction']))
        self.assertTrue(np.isnan(result['precision']))
        self.assertTrue(np.isnan(result['disagreement_union']))
        self.assertEqual(result['missed_share'],0)
        self.assertEqual(result['false_positive_rate'],0)

    def test_unknown_units_and_no_missing_as_zero(self):
        self.assertAlmostEqual(float(to_celsius([273.15],'K')[0]),0)
        self.assertTrue(np.isnan(to_celsius(np.ma.array([999.],mask=[True]),'K')[0]))
        with self.assertRaises(ValueError):to_celsius([20],'')
        with self.assertRaises(ValueError):area_metrics(np.array([[1,0,0,0]]),[0],[1])
        with self.assertRaises(ValueError):area_metrics(np.array([[1,0,0,0]]),[2],[1])


if __name__=='__main__':unittest.main()
