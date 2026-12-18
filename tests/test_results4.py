import unittest,tomllib
from pathlib import Path
import numpy as np
from heat_bias.results4 import state_index,combo_index,event_fields,FIELDS,utci_c


class Results4Tests(unittest.TestCase):
    def setUp(self):
        self.opts=tomllib.loads((Path(__file__).resolve().parents[1]/'config/results4.toml').read_text(encoding='utf-8'))

    def test_inclusive_heat_threshold_and_exclusive_false_positive(self):
        t=np.array([34.9,35.,35.,34.9]);u=np.array([35.,34.9,35.,34.9])
        np.testing.assert_array_equal(state_index(t,u),[0,1,2,-1])

    def test_joint_bin_boundaries_are_lower_inclusive(self):
        a,shape=combo_index(np.array([34.999,35.]),np.array([19.999,20.]),np.array([1.999,2.]),np.array([19.999,20.]),self.opts)
        x=np.array(np.unravel_index(a,shape)).T
        np.testing.assert_array_equal(x,[[4,1,1,2],[5,2,2,3]])

    def test_model_domain_does_not_drop_original_environment(self):
        t=np.array([32.,32.]);u=np.array([36.,36.]);dew=np.array([22.,22.]);v=np.array([2.,18.]);m=np.array([52.,52.])
        values,finite,valid,consistent,e,d=event_fields(t,u,dew,v,m,self.opts)
        np.testing.assert_array_equal(finite,[True,True]);np.testing.assert_array_equal(valid,[True,False])
        np.testing.assert_array_equal(values[:,FIELDS.index('environment_hours')],[1,1])
        self.assertEqual(values[1,FIELDS.index('model_valid_hours')],0)

    def test_single_input_radiation_change_and_source_label_scope(self):
        t=np.array([32.,32.]);dew=np.array([22.,22.]);v=np.array([2.,2.]);m=np.array([52.,52.])
        initial=event_fields(t,np.array([40.,20.]),dew,v,m,self.opts)
        values,finite,valid,consistent,e,d=initial
        self.assertTrue(consistent[0]);self.assertFalse(consistent[1])
        self.assertEqual(values[1,FIELDS.index('no_radiation_label_flip_hours')],0)
        self.assertTrue(values[0,FIELDS.index('radiation_increment_c')]>0)
        self.assertLess(float(utci_c(t[0],e[0],v[0],0)),35.)


if __name__=='__main__':unittest.main()
