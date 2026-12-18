import unittest
import numpy as np
from heat_bias.daily import aggregate_hours,daily_fields,DayRuns


class DailyTests(unittest.TestCase):
    def test_thresholds_wrong_hour_and_incomplete_day(self):
        t=np.full((72,2),20.);u=t.copy();valid=np.ones_like(t,bool)
        u[8,0]=35;t[20,0]=35
        u[24:48,0]=38;t[24:48,0]=38
        u[49,0]=35;valid[48,0]=False
        vc,heat,ta,hit,tm,um=aggregate_hours(t,u,valid,[32,35,38])
        self.assertEqual(hit[0,0,1,1],0);self.assertEqual(heat[0,0,1],1)
        self.assertEqual(ta[0,0,1],1);self.assertEqual(hit[1,0,2,2],24)
        fields=daily_fields(vc,heat[:,:,1],ta[:,:,1],hit[:,:,1,1])
        self.assertEqual(fields[0,0,1],1)
        self.assertEqual(fields[0,0,12],1)
        self.assertEqual(fields[2,0,0],0);self.assertEqual(fields[2,0,16],1)
        self.assertTrue(np.isnan(tm[2,0]))

    def test_day_runs_cross_blocks_and_censor_missing(self):
        flags=np.array([0,1,1,1,0,1,1,0,1,0],bool)[:,None]
        valid=np.ones_like(flags);valid[7]=False
        r=DayRuns([1])
        for a,b in [(0,3),(3,6),(6,10)]:r.feed(flags[a:b],np.zeros_like(flags[a:b]),valid[a:b],np.arange(a,b))
        r.finish();lengths,counts=r.exact()
        np.testing.assert_array_equal(lengths,[3]);np.testing.assert_array_equal(counts,[[1]])
        self.assertEqual(r.censored[0,0],2);self.assertEqual(r.all_heat[0],6)


if __name__=='__main__':unittest.main()
