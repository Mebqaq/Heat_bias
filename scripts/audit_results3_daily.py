import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import sys,json,argparse
from pathlib import Path
import numpy as np
import pandas as pd
from netCDF4 import Dataset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from heat_bias.project import ROOT,Run,read_config,write_json,digest,publish
from heat_bias.source_qc import read_policy,accepted_hours


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def scalar_runs(flag,valid):
    hist={};cut_count=0;cut_days=0;i=0
    while i<len(flag):
        if not flag[i]:i+=1;continue
        a=i
        while i<len(flag) and flag[i]:i+=1
        length=i-a
        cut=a==0 or i==len(flag) or not valid[a-1] or not valid[i]
        if cut:cut_count+=1;cut_days+=length
        else:hist[length]=hist.get(length,0)+1
    return hist,cut_count,cut_days


def main():
    parser=argparse.ArgumentParser();parser.add_argument('summary',type=Path);args=parser.parse_args()
    path=args.summary.resolve();run=Run('results3_daily_independent_audit',read_config())
    try:
        run.input(path);s=read(path);parent=read(ROOT/'runs'/s['run_id']/'manifest.json');assert parent['status']=='completed'
        for output in parent['outputs']:assert digest(Path(output['path']))==output['sha256']
        support=read(s['support']);space=read(support['spatial']);qc=read_policy()
        assert qc['_sha256']==s['source_quality_sha256']
        for p in [Path(s['support']),Path(support['spatial']),Path(support['arrays']),Path(space['overlap']),Path(qc['_path'])]:run.input(p)
        with np.load(s['grid_statistics']) as z:
            all_cells=z['cell_indices'];stat=z['daily_stats'];complete_counts=z['complete_days'];area=z['area_m2']
        chosen=np.linspace(0,len(all_cells)-1,12).round().astype(int);candidate=all_cells[chosen]
        sampled_ok=[];sampled_heat=[];sampled_hit=[];raw_checks=0
        for item,dayinfo in zip(support['panels'],s['daily_grid_files']):
            panel=read(item['description']);run.input(Path(item['description']))
            with Dataset(panel['data']) as src,Dataset(dayinfo['path']) as daily:
                src.set_auto_mask(False);daily.set_auto_mask(False);hours=src['utc_hours'][:];nt=len(hours);nd=nt//24
                t=np.empty((nt,len(candidate)));u=np.empty_like(t)
                for block in np.unique(candidate//256):
                    lo=int(block*256);hi=min(lo+256,len(src.dimensions['cell']));loc=np.flatnonzero(candidate//256==block)
                    t[:,loc]=src['temperature_c'][:,lo:hi][:,candidate[loc]-lo]
                    u[:,loc]=src['utci_c'][:,lo:hi][:,candidate[loc]-lo]
                v=np.isfinite(t)&np.isfinite(u)&accepted_hours(hours,qc)[:,None]
                vc=v.reshape(nd,24,-1).sum(1);ok=vc==24
                np.testing.assert_array_equal(daily['valid_hours'][:,chosen],vc)
                expected_days=(hours[::24]+8).astype('datetime64[h]').astype('datetime64[D]').astype(np.int32)
                np.testing.assert_array_equal(daily['day_since_epoch'][:],expected_days)
                tm=t.reshape(nd,24,-1).max(1);um=u.reshape(nd,24,-1).max(1);tm[~ok]=np.nan;um[~ok]=np.nan
                np.testing.assert_allclose(daily['temperature_max_c'][:,chosen],tm,equal_nan=True,rtol=0,atol=0)
                np.testing.assert_allclose(daily['utci_max_c'][:,chosen],um,equal_nan=True,rtol=0,atol=0)
                primary_heat=primary_hit=None
                for i,target in enumerate([32,35,38]):
                    hu=((u>=target)&v).reshape(nd,24,-1).sum(1)
                    np.testing.assert_array_equal(daily['utci_hours'][:,chosen,i],hu)
                    for j,threshold in enumerate([32,35,38]):
                        ta=((t>=threshold)&v).reshape(nd,24,-1).sum(1)
                        h=((u>=target)&(t>=threshold)&v).reshape(nd,24,-1).sum(1)
                        np.testing.assert_array_equal(daily['temperature_hours'][:,chosen,j],ta)
                        np.testing.assert_array_equal(daily['hit_hours'][:,chosen,i,j],h)
                        raw_checks+=h.size
                        if i==j==1:primary_heat=hu;primary_hit=h
                sampled_ok.append(ok);sampled_heat.append(primary_heat>0);sampled_hit.append(primary_hit>0)
            run.guard.check()
        ok=np.concatenate(sampled_ok);heat=np.concatenate(sampled_heat)&ok;hit=np.concatenate(sampled_hit)&ok
        exact_checks=0
        for kind,flags in [('heat_occurrence_days',heat),('all_heat_hours_missed_days',heat&~hit)]:
            runfile=next(Path(p) for p in s['exact_run_files'] if Path(p).name.startswith(kind))
            with np.load(runfile) as z:
                lengths=z['lengths_days'];counts=z['grid_run_counts'][:,chosen];cut=z['grid_censored_runs'][chosen]
                for j in range(len(chosen)):
                    actual,cens,days=scalar_runs(flags[:,j],ok[:,j])
                    expected={int(d):int(c) for d,c in zip(lengths,counts[:,j]) if c}
                    assert actual==expected and cens==cut[j,0] and days==cut[j,1]
                    assert sum(d*c for d,c in actual.items())+days==int(flags[:,j].sum())
                    exact_checks+=1

        meta=pd.read_csv(path.parent/'geographies.csv',dtype={'code':str});overlap=pd.read_csv(space['overlap'],dtype={'city_code':str})
        mapping=np.full(int(all_cells.max())+1,-1,int);mapping[all_cells]=np.arange(len(all_cells))
        overlap=overlap.loc[overlap.cell<len(mapping)].copy();overlap['position']=mapping[overlap.cell]
        overlap=overlap.loc[overlap.position>=0]
        metrics=pd.read_csv(path.parent/'geography_daily_nine_thresholds.csv',dtype={'code':str}).set_index(['code','utci_c','temperature_c'])
        summaries_checked=0
        for place in meta.itertuples():
            if place.code=='ALL':pos=np.arange(len(area));w=area/area.sum()
            else:
                a=overlap.loc[overlap.city_code==place.code];pos=a.position.to_numpy();w=a.area_m2.to_numpy();w=w/w.sum()
            values=np.sum(stat[:,:,pos,:]*w[None,None,:,None],axis=2)
            complete=float(complete_counts[pos]@w)
            for i,utci in enumerate([32,35,38]):
                for j,threshold in enumerate([32,35,38]):
                    row=metrics.loc[(place.code,utci,threshold)]
                    want=values[i,j];original_columns=['heat_days','all_heat_missed_days','partly_captured_heat_days','all_hours_captured_heat_days','any_missed_heat_days','false_positive_days','any_disagreement_days','heat_hours','hit_hours','miss_hours','false_hours','correct_hours','daily_max_hit_days','daily_max_missed_days','daily_max_false_days','daily_max_correct_days','excluded_incomplete_heat_hours']
                    np.testing.assert_allclose(row[original_columns].to_numpy(float),want,rtol=5e-12,atol=1e-9)
                    assert abs(row.complete_days-complete)<1e-8
                    if want[0]>0:assert abs(row.fraction_heat_days_all_heat_missed-want[1]/want[0])<1e-12
                    summaries_checked+=1
            run.guard.check()
        report=dict(status='accepted_full_daily_analysis',run_id=run.id,analysis=str(path),analysis_sha256=digest(path),
            sample_fixed_grid_positions=chosen.tolist(),independent_source_grid_hours=175320*len(chosen),
            independent_nine_combination_daily_counts_checked=raw_checks,independent_exact_run_grid_checks=exact_checks,
            all_geography_threshold_summaries_checked=summaries_checked,
            all_twenty_year_full_grid_raw_monthly_counts_match_accepted_hourly_counts=all(r['all_nine_threshold_monthly_and_annual_grid_counts_exact'] for r in s['annual_checks']),
            dates_and_leap_days_verified=True,missing_day_censoring_verified=True,
            limits='Independent source reconstruction covers 12 fixed grids, all study hours and all nine thresholds. Raw full-grid monthly equivalence checked by production. Complete-day rules differ from hourly estimands; no trend inference.')
        acceptance=path.parent/'acceptance.json';write_json(acceptance,report);run.output(acceptance)
        dataset=ROOT/'data/processed/results3_daily'/run.id/'dataset.json'
        write_json(dataset,dict(status='accepted_daily_dataset_manifest',analysis=str(path),analysis_sha256=digest(path),acceptance=str(acceptance),
            daily_grid_files=s['daily_grid_files'],geography_daily=s['geography_daily'],grid_statistics=s['grid_statistics'],exact_run_files=s['exact_run_files'],
            note='Validated dataset registry references immutable reconstructable files under data/interim; no duplicate multi-gigabyte data copy.'))
        run.output(dataset);run.finish()
        publish(ROOT/'results/results3/daily/current.json',path,run,status='accepted_full_daily_analysis',acceptance=str(acceptance),dataset=str(dataset))
        print(json.dumps(report,ensure_ascii=False,indent=2))
    except BaseException as error:
        run.finish(error);raise


if __name__=='__main__':main()
