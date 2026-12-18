import unittest
import numpy as np
from scipy.stats import t as student_t
from heat_bias.trend_core import annual_hac,holm_fixed_family


class TrendValidation(unittest.TestCase):
    def test_hac_against_independent_scalar_formula(self):
        years=np.arange(2006,2026,dtype=float)
        x=years-years.mean()
        values=0.03+0.0005*x+0.002*np.sin(x/2)+0.001*np.cos(x)
        result=annual_hac(years,values)
        slope,intercept=np.polyfit(years,values,1)
        residual=values-(intercept+slope*years)
        z=x*residual
        variance=(20/18)*(np.sum(z*z)+np.sum(z[1:]*z[:-1]))/(np.sum(x*x)**2)
        se=variance**0.5
        self.assertAlmostEqual(result['slope_pp_per_decade'],slope*1000,places=10)
        self.assertAlmostEqual(result['se_pp_per_decade'],se*1000,places=10)
        self.assertAlmostEqual(result['p_raw'],2*student_t.sf(abs(slope/se),18),places=10)

    def test_missing_and_degenerate_are_not_significant(self):
        years=np.arange(2006,2026)
        values=np.full(20,0.1);values[3]=np.nan
        self.assertEqual(annual_hac(years,values)['status'],'incomplete')
        result=annual_hac(years,np.full(20,0.1))
        self.assertEqual(result['status'],'degenerate_uncertainty')
        self.assertTrue(np.isnan(result['p_raw']))
        with self.assertRaises(ValueError):annual_hac(np.r_[years[:-1],years[-2]],np.arange(20.))

    def test_holm_family_with_missing_preserves_size(self):
        np.testing.assert_allclose(holm_fixed_family([0.01,0.04,0.03],3),[0.03,0.06,0.06])
        np.testing.assert_allclose(holm_fixed_family([0.01,np.nan,0.04],3),[0.03,np.nan,0.08],equal_nan=True)

if __name__=='__main__':unittest.main()
