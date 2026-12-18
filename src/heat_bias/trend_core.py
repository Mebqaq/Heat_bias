from __future__ import annotations
import numpy as np
from scipy.stats import t as student_t


def annual_hac(years, values, lag=1, minimum_years=20, confidence=0.95):
    years=np.asarray(years,dtype=float);values=np.asarray(values,dtype=float)
    if years.ndim!=1 or years.shape!=values.shape or not np.isfinite(years).all() or len(set(years))!=len(years):
        raise ValueError('Years and values must be aligned, unique, one-dimensional observations')
    finite=np.isfinite(values)
    n=int(finite.sum())
    result=dict(n_years=n,slope_pp_per_decade=np.nan,se_pp_per_decade=np.nan,
                ci_low_pp_per_decade=np.nan,ci_high_pp_per_decade=np.nan,p_raw=np.nan,status='incomplete')
    if n!=len(years) or n<minimum_years:return result
    if not np.all(np.diff(years)==1) or lag<0 or lag>=n or not 0<confidence<1:
        raise ValueError('Require consecutive ordered years and a valid HAC specification')
    x=years-years.mean();design=np.column_stack((np.ones(n),x))
    beta=np.linalg.lstsq(design,values,rcond=None)[0]
    residual=values-design@beta
    score=design*residual[:,None]
    omega=score.T@score
    for k in range(1,lag+1):
        cross=score[k:].T@score[:-k]
        omega+=(1-k/(lag+1))*(cross+cross.T)
    bread=np.linalg.inv(design.T@design)
    covariance=(n/(n-2))*bread@omega@bread
    variance=float(covariance[1,1])
    if variance < -1e-20:raise ValueError('HAC slope variance is negative')
    se=np.sqrt(max(variance,0.0))
    scale=1000.0
    result['slope_pp_per_decade']=float(beta[1]*scale)
    if se<=1e-15:
        result['status']='degenerate_uncertainty'
        return result
    quantile=student_t.ppf((1+confidence)/2,n-2)
    result.update(se_pp_per_decade=float(se*scale),
                  ci_low_pp_per_decade=float((beta[1]-quantile*se)*scale),
                  ci_high_pp_per_decade=float((beta[1]+quantile*se)*scale),
                  p_raw=float(2*student_t.sf(abs(beta[1]/se),n-2)),status='estimated')
    return result


def holm_fixed_family(values, family_size):
    p=np.asarray(values,dtype=float)
    if p.ndim!=1 or family_size<len(p) or np.any((p[np.isfinite(p)]<0)|(p[np.isfinite(p)]>1)):
        raise ValueError('Invalid p-values or family size')
    result=np.full(p.shape,np.nan)
    order=np.flatnonzero(np.isfinite(p))
    order=order[np.argsort(p[order],kind='stable')]
    running=0.0
    for rank,index in enumerate(order):
        running=max(running,(family_size-rank)*p[index])
        result[index]=min(1.0,running)
    return result
