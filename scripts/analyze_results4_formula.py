import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,tomllib,inspect,hashlib
from pathlib import Path
import numpy as np,pandas as pd,thermofeel
from scipy.optimize import brentq
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from heat_bias.project import ROOT,Run,read_config,write_json,publish
from heat_bias.results4 import utci_c


def main():
    run=Run('results4_formula',read_config());out=ROOT/'results/results4/formula'/run.id;out.mkdir(parents=True)
    try:
        protocol=ROOT/'config/results4.toml';run.input(protocol);opts=tomllib.loads(protocol.read_text(encoding='utf-8'))
        delta=np.arange(opts['formula_radiant_min_c'],opts['formula_radiant_max_c']+.01,opts['formula_radiant_step_c'])
        rows=[];responses=[];maxroot=0.;nonmonotone=0
        for t in opts['formula_air_c']:
            sat=float(thermofeel.calculate_saturation_vapour_pressure(np.asarray([t+273.15]))[0])
            for e in opts['formula_vapour_hpa']:
                if e>sat:continue
                for v in opts['formula_wind_m_s']:
                    u=utci_c(np.full_like(delta,t),np.full_like(delta,e),np.full_like(delta,v),delta)
                    monotone=bool(np.all(np.diff(u)>0));nonmonotone+=not monotone
                    for d,w in zip(delta,u):responses.append((t,e,v,float(d),float(w),float(w-t)))
                    for target in opts['formula_thresholds_c']:
                        f=u-target;roots=[]
                        for a in range(len(delta)-1):
                            if f[a]==0:roots.append(float(delta[a]))
                            elif f[a]*f[a+1]<0:
                                root=brentq(lambda d:float(utci_c(t,e,v,d)-target),delta[a],delta[a+1],xtol=1e-11)
                                roots.append(root);maxroot=max(maxroot,abs(float(utci_c(t,e,v,root)-target)))
                        if f[-1]==0:roots.append(float(delta[-1]))
                        row=dict(air_c=t,vapour_hpa=e,wind_m_s=v,utci_target_c=target,
                                 monotone_radiant_response=monotone,root_count=len(roots),
                                 minimum_utci_c=float(u.min()),maximum_utci_c=float(u.max()),
                                 critical_radiant_difference_c=roots[0] if len(roots)==1 else np.nan,
                                 all_crossings_c=json.dumps(roots))
                        rows.append(row)
        path=out/'radiant_threshold_boundaries.csv';pd.DataFrame(rows).to_csv(path,index=False);run.output(path)
        p=out/'formula_response_grid.csv.gz';pd.DataFrame(responses,columns=['air_c','vapour_hpa','wind_m_s','radiant_difference_c','utci_c','utci_minus_air_c']).to_csv(p,index=False);run.output(p)
        summary=out/'summary.json';write_json(summary,dict(status='formula_computed_pending_independent_audit',run_id=run.id,
            protocol=str(protocol),boundary_rows=len(rows),response_points=len(responses),nonmonotone_parameter_combinations=nonmonotone,
            maximum_root_residual_c=maxroot,implementation='thermofeel 2.2.0 published sixth-degree polynomial',
            polynomial_source_sha256=hashlib.sha256(inspect.getsource(thermofeel.calculate_utci_polynomial).encode()).hexdigest(),
            boundaries=str(path),responses=str(p),
            missed_rule='air<air_threshold and polynomial>=UTCI_threshold',
            false_positive_rule='air>=air_threshold and polynomial<UTCI_threshold',
            note='Numerical response grid in stated input domain; all sign changes bracketed, no assumed global monotonicity. Real atmospheric frequency requires observations.'))
        run.output(summary);run.finish();publish(ROOT/'results/results4/formula/current.json',summary,run,status='computed_pending_audit')
        print(str(summary),flush=True)
    except BaseException as e:run.finish(e);raise


if __name__=='__main__':main()
