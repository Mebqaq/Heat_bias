import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import json
from pathlib import Path
import sys
import tomllib
import numpy as np
import pandas as pd
from netCDF4 import Dataset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from heat_bias.project import ROOT,Run,read_config,open_pointer,digest,write_json
from heat_bias.pipeline import local_hours


def main():
    cfg=read_config();run=Run('missingness_diagnostics',cfg)
    try:
        spatial_path,_=open_pointer(ROOT/'data/interim/spatial/current.json',cfg,run)
        support_path,_=open_pointer(ROOT/'data/processed/support_current.json',cfg,run)
        spatial=json.loads(spatial_path.read_text(encoding='utf-8'))
        support=json.loads(support_path.read_text(encoding='utf-8'))
        if support['spatial_sha256']!=digest(spatial_path):raise ValueError('Support/spatial mismatch')
        if digest(Path(support['source_qc']))!=support['source_qc_sha256']:raise ValueError('Source quality policy changed')
        policy=tomllib.loads(Path(support['source_qc']).read_text(encoding='utf-8'))
        excluded_days=np.asarray(policy['excluded_utc_days'],dtype='datetime64[D]')
        with np.load(spatial['arrays']) as ds:area=ds['area_m2'];flat=ds['flat_indices']
        with np.load(support['arrays']) as ds:selected=ds['selected'];support_flat=ds['flat_indices']
        if not np.array_equal(flat,support_flat):raise ValueError('Fixed-support grid mismatch')
        weights=[('candidate_grid',area),('fixed_common_grid',area*selected)]
        thresholds=np.asarray(cfg['temperature_thresholds_c'])
        targets=np.asarray(cfg['utci_targets_c'])
        metrics=['joint','temperature_only','utci_only','neither','source_timestamp_missing',
                 'source_qc_excluded','joint_source_qc_excluded']
        metrics += [f'air_ge_{a:g}_observed' for a in thresholds]+[f'air_ge_{a:g}_utci_missing' for a in thresholds]
        metrics += [f'utci_ge_{c:g}_observed' for c in targets]+[f'utci_ge_{c:g}_air_missing' for c in targets]
        results=[]
        for year in range(cfg['start_year'],cfg['end_year']+1):
            path,_=open_pointer(ROOT/'data/interim/pairs'/f'{year}.json',cfg,run)
            meta=json.loads(path.read_text(encoding='utf-8'))
            if meta['year']!=year or meta['spatial_sha256']!=digest(spatial_path) or digest(Path(meta['data']))!=meta['data_sha256']:
                raise ValueError(f'Panel provenance mismatch: {year}')
            hours=local_hours(f'{year}-01-01',f'{year+1}-01-01')
            months=pd.DatetimeIndex(hours).month.to_numpy()
            values=np.zeros((len(weights),13,len(metrics)),float)
            nhours=np.array([len(hours)]+[int((months==m).sum()) for m in range(1,13)])
            with Dataset(meta['data']) as ds:
                ds.set_auto_mask(False)
                if not np.array_equal(ds['flat_index'][:],flat):raise ValueError('Panel grid mismatch')
                utc_days=np.asarray(ds['utc_hours'][:],dtype=np.int64).astype('datetime64[h]').astype('datetime64[D]')
                quality_excluded=np.isin(utc_days,excluded_days)
                for start in range(0,len(hours),168):
                    stop=min(start+168,len(hours))
                    t,u=ds['temperature_c'][start:stop,:],ds['utci_c'][start:stop,:]
                    finite_t,finite_u=np.isfinite(t),np.isfinite(u)
                    source=np.asarray(ds['source_hour_present'][start:stop])
                    qc=np.broadcast_to(quality_excluded[start:stop,None],finite_t.shape)
                    masks=[finite_t&finite_u,finite_t&~finite_u,~finite_t&finite_u,~finite_t&~finite_u,
                           np.broadcast_to((source==0)[:,None],finite_t.shape),qc,finite_t&finite_u&qc]
                    masks += [finite_t&(t>=a) for a in thresholds]+[finite_t&(t>=a)&~finite_u for a in thresholds]
                    masks += [finite_u&(u>=c) for c in targets]+[finite_u&(u>=c)&~finite_t for c in targets]
                    period_masks=[np.ones(stop-start,bool)]+[months[start:stop]==m for m in range(1,13)]
                    for p,which in enumerate(period_masks):
                        if not which.any():continue
                        for k,mask in enumerate(masks):
                            percell=mask[which].sum(axis=0)
                            for g,(_,w) in enumerate(weights):values[g,p,k]+=np.dot(percell,w)
                    run.guard.check()
            for g,(group,w) in enumerate(weights):
                if w.sum()<=0:raise ValueError('No valid area for quality diagnostic')
                for p in range(13):
                    counts=values[g,p]
                    nominal=float(w.sum()*nhours[p])
                    if not np.isclose(counts[:4].sum(),nominal,rtol=1e-12,atol=1e-2):
                        raise ValueError('Missingness states do not conserve expected area-time')
                    row=dict(year=year,scope=group,period_type='annual' if p==0 else 'month',period_value=p,
                             calendar_hours=int(nhours[p]),area_m2=float(w.sum()),nominal_area_hours=nominal)
                    for metric,value in zip(metrics,counts):row[metric+'_area_hours']=float(value)
                    row['joint_fraction_of_calendar']=float(counts[0]/nominal)
                    row['effective_joint_fraction_of_calendar']=float((counts[0]-counts[6])/nominal)
                    for a in thresholds:
                        denominator=row[f'air_ge_{a:g}_observed_area_hours']
                        row[f'air_ge_{a:g}_utci_missing_fraction']=row[f'air_ge_{a:g}_utci_missing_area_hours']/denominator if denominator else np.nan
                    for c in targets:
                        denominator=row[f'utci_ge_{c:g}_observed_area_hours']
                        row[f'utci_ge_{c:g}_air_missing_fraction']=row[f'utci_ge_{c:g}_air_missing_area_hours']/denominator if denominator else np.nan
                    results.append(row)
            print(f'missingness checked: {year}',flush=True)
        out=ROOT/'results/tables'/run.id;out.mkdir(parents=True)
        table=out/'missingness_annual_month.csv';temp=Path(str(table)+'.partial')
        pd.DataFrame(results).to_csv(temp,index=False,na_rep='')
        if len(pd.read_csv(temp))!=len(results):raise ValueError('Missingness table readback failed')
        temp.replace(table)
        report=ROOT/'results/reports'/f'{run.id}.json'
        write_json(report,dict(kind='missingness_diagnostics',support=str(support_path),support_sha256=digest(support_path),
                               source_qc=support['source_qc'],source_qc_sha256=support['source_qc_sha256'],
                               table=str(table),table_sha256=digest(table),rows=len(results),
                               scopes=[x[0] for x in weights],interpretation='QA; missing is never classified as heat/no-heat'))
        run.output(table);run.output(report);run.finish();print(str(report),flush=True)
    except BaseException as error:
        run.finish(error);raise

if __name__=='__main__':main()
