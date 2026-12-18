import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from netCDF4 import Dataset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from heat_bias.project import ROOT, Run, read_config, write_json, publish, digest
from heat_bias.source_qc import read_policy, accepted_hours


def main():
    summary_path=Path(sys.argv[1]).resolve()
    run=Run('results3_independent_audit',read_config())
    try:
        run.input(summary_path)
        summary=json.loads(summary_path.read_text(encoding='utf-8'))
        if [r['year'] for r in summary['annual_checks']]!=list(range(2006,2026)) or not all(r['exact_grid_month_hour_match'] for r in summary['annual_checks']):
            raise ValueError('Missing full-grid annual equivalence checks')
        if not summary['complete_and_censored_conserve_heat_and_hits']:
            raise ValueError('Missing hour conservation check')
        parent=ROOT/'runs'/summary['run_id']/'manifest.json'
        run.input(parent)
        manifest=json.loads(parent.read_text(encoding='utf-8'))
        if manifest['status']!='completed': raise ValueError('Incomplete source run')

        for output in manifest['outputs']:
            if digest(Path(output['path']))!=output['sha256']: raise ValueError('Changed output')
        support_path=ROOT/summary['protocol']['support']
        run.input(support_path)
        support=json.loads(support_path.read_text(encoding='utf-8'))
        qc=read_policy()
        run.input(Path(qc['_path']))
        with np.load(summary['grid_arrays']) as z:
            selected=z['cell_indices']

            positions=np.linspace(0,len(selected)-1,8).round().astype(int)
            candidate=selected[positions]
            expected_joint=z['month_hour_HLFC'][:,:,positions,:]
            expected_stats=z['spell_stats'][:,positions,:]
            expected_censor=z['censored_spells'][positions]
        temps=[]; utcis=[]; validities=[]; months=[]; clocks=[]; times=[]
        for item in support['panels']:
            path=Path(item['description']); run.input(path)
            panel=json.loads(path.read_text(encoding='utf-8'))
            with Dataset(panel['data']) as ds:
                ds.set_auto_mask(False)
                hour=np.asarray(ds['utc_hours'][:])
                t=np.empty((len(hour),len(candidate)))
                u=np.empty_like(t)
                for j,c in enumerate(candidate):

                    left=int(c//256*256); right=min(left+256,len(ds.dimensions['cell']))
                    t[:,j]=ds['temperature_c'][:,left:right][:,c-left]
                    u[:,j]=ds['utci_c'][:,left:right][:,c-left]
                valid=np.isfinite(t)&np.isfinite(u)&accepted_hours(hour,qc)[:,None]
            date=pd.DatetimeIndex((hour+8).astype('datetime64[h]'))
            temps.append(t); utcis.append(u); validities.append(valid)
            months.append(date.month.to_numpy()); clocks.append(date.hour.to_numpy()); times.append(hour)
            run.guard.check()
        t=np.concatenate(temps); u=np.concatenate(utcis); valid=np.concatenate(validities)
        month=np.concatenate(months); clock=np.concatenate(clocks); time=np.concatenate(times)
        if np.any(np.diff(time)!=1): raise ValueError('Source time discontinuity')
        heat=(u>=35)&valid; identified=(t>=35)&valid
        actual_joint=np.zeros_like(expected_joint)
        stats=np.zeros_like(expected_stats); censored=np.zeros_like(expected_censor)
        for j in range(len(candidate)):
            for h in range(24):
                for m in range(1,13):
                    ix=(clock==h)&(month==m)&valid[:,j]
                    actual_joint[m-1,h,j]=[np.count_nonzero(ix&heat[:,j]&identified[:,j]),
                                           np.count_nonzero(ix&heat[:,j]&~identified[:,j]),
                                           np.count_nonzero(ix&~heat[:,j]&identified[:,j]),
                                           np.count_nonzero(ix&~heat[:,j]&~identified[:,j])]
            i=0
            while i<len(heat):
                if not heat[i,j]:
                    i+=1; continue
                start=i
                while i<len(heat) and heat[i,j]: i+=1
                length=i-start
                seen=np.flatnonzero(identified[start:i,j])
                hits=len(seen)
                cut=start==0 or i==len(heat) or not valid[start-1,j] or not valid[i,j]
                if cut:
                    censored[j]+=[1,length,hits]; continue

                b=0 if length==1 else 1 if length==2 else 2 if length<6 else 3 if length<12 else 4 if length<24 else 5
                delay=int(seen[0]) if hits else 0
                tail=length-1-int(seen[-1]) if hits else 0
                internal=length-hits-delay-tail if hits else 0
                runs=0
                for k in range(start,i):
                    if identified[k,j] and (k==start or not identified[k-1,j]): runs+=1
                stats[b,j]+=[1,length,hits,int(hits==0),int(hits==length),int(0<hits<length),
                             delay,tail,internal,int(delay>0),int(tail>0),int(internal>0),runs]
        np.testing.assert_array_equal(actual_joint,expected_joint)
        np.testing.assert_array_equal(stats,expected_stats)
        np.testing.assert_array_equal(censored,expected_censor)
        report=dict(status='accepted_exploratory_temporal_structure',analysis=str(summary_path),
                    analysis_sha256=digest(summary_path),run_id=run.id,
                    outcome_free_selected_positions=positions.tolist(),candidate_cells=candidate.tolist(),
                    independently_checked_grid_hours=int(heat.size),
                    exact_joint_month_hour_elements=int(actual_joint.size),
                    exact_spell_summary_elements=int(stats.size+censored.size),
                    twenty_year_source_clock_continuous=True,
                    all_twenty_year_full_grid_marginals_match_accepted_counts=True,
                    source_hourly_quality_caution_retained=True,
                    note='Independent scalar audit covers eight fixed grids over the full study, not every full-grid spell. Full-grid monthly/hourly equivalence and heat/hour conservation are checked by production.')
        p=summary_path.parent/'acceptance.json'; write_json(p,report); run.output(p)
        run.finish()
        publish(ROOT/'results/results3/current.json',summary_path,run,acceptance=str(p),status=report['status'])
        print(json.dumps(report,ensure_ascii=False,indent=2))
    except BaseException as e:
        run.finish(e); raise


if __name__=='__main__': main()
