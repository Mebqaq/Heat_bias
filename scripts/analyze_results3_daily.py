import os
for _k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_k]='1'
import sys,json,tomllib,logging,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from netCDF4 import Dataset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from heat_bias.project import load_generated, annual_count_sources
from heat_bias.project import ROOT,Run,read_config,write_json,digest
from heat_bias.source_qc import read_policy,accepted_hours
from heat_bias.daily import aggregate_hours,states,daily_fields,DayRuns,STAT_FIELDS,GEO_FIELDS
from analyze_results3 import geography,weighted,checked


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def ratios(values,valid_days):
    a=dict(zip(STAT_FIELDS,map(float,values)))
    def r(x,y):return x/y if y>0 else np.nan
    a.update(complete_days=float(valid_days),heat_days_per_year=a['heat_days']/20,
        all_heat_missed_days_per_year=a['all_heat_missed_days']/20,
        fraction_heat_days_all_heat_missed=r(a['all_heat_missed_days'],a['heat_days']),
        fraction_heat_days_partly_captured=r(a['partly_captured_heat_days'],a['heat_days']),
        fraction_heat_days_all_hours_captured=r(a['all_hours_captured_heat_days'],a['heat_days']),
        mean_heat_hours_per_heat_day=r(a['heat_hours'],a['heat_days']),
        mean_miss_hours_per_heat_day=r(a['miss_hours'],a['heat_days']),
        hourly_miss_fraction_on_complete_days=r(a['miss_hours'],a['heat_hours']),
        hourly_false_positive_rate_on_complete_days=r(a['false_hours'],a['false_hours']+a['correct_hours']),
        hourly_disagreement_on_complete_days=r(a['miss_hours']+a['false_hours'],valid_days*24),
        daily_max_miss_fraction=r(a['daily_max_missed_days'],a['daily_max_hit_days']+a['daily_max_missed_days']))
    return a


def main():
    cfg=read_config();protocol_path=ROOT/'config/results3_daily.toml';protocol=tomllib.loads(protocol_path.read_text(encoding='utf-8'))
    run=Run('results3_daily_full',cfg);out=ROOT/'results/results3/daily'/run.id;out.mkdir(parents=True)
    data=ROOT/'data/interim/results3_daily'/run.id;data.mkdir(parents=True)
    geods=None
    try:
        run.input(protocol_path);shutil.copyfile(protocol_path,run.directory/'results3_daily.toml')
        hourly_path=load_generated('results/results3/current.json', cfg, run);run.input(hourly_path);hourly=read(hourly_path)
        acceptance=hourly_path.parent/'acceptance.json';run.input(acceptance)
        assert read(acceptance)['analysis_sha256']==digest(hourly_path)
        support_path=ROOT/hourly['protocol']['support'];run.input(support_path);support=read(support_path)
        checked(support['arrays'],support['arrays_sha256'],run)
        space=read(checked(support['spatial'],support['spatial_sha256'],run));checked(space['arrays'],space['arrays_sha256'],run)
        with np.load(support['arrays']) as z:
            selected=z['selected'];area=z['area_m2'][selected];flat=z['flat_indices']
        indices=np.flatnonzero(selected);n=len(indices)
        meta,wm,geoarea=geography(support,space,selected,run);ng=len(meta)
        assert n==14783 and ng==358
        qc=read_policy();checked(qc['_path'],support['source_qc_sha256'],run)
        registry={r['year']: r for r in annual_count_sources(cfg, run)}
        accum=np.zeros((3,3,n,len(STAT_FIELDS)),np.int64)
        valid_total=np.zeros(n,np.int32);valid_month=np.zeros((12,n),np.int32)
        monthly=np.zeros((12,3,3,n,len(STAT_FIELDS)),np.int64)
        heatruns=DayRuns(area);missruns=DayRuns(area)
        geo_path=data/'geography_daily_primary.nc'
        geods=Dataset(geo_path,'w');geods.createDimension('day',None);geods.createDimension('geography',ng);geods.createDimension('field',len(GEO_FIELDS))
        geods.createVariable('day_since_epoch','i4',('day',))
        geods.createVariable('values','f8',('day','geography','field'),zlib=True,complevel=4,chunksizes=(7,ng,len(GEO_FIELDS)),fill_value=np.nan)
        geods.createVariable('complete_area_fraction','f8',('day','geography'),zlib=True,complevel=4,chunksizes=(7,ng))
        geods.field_names=json.dumps(GEO_FIELDS);geods.geography_codes=json.dumps(meta.code.to_list());geods.clock='Beijing UTC+8'
        geods.description='Daily values average only complete grid-day area with fixed base weights; zero complete area yields NaN. Fraction fields denote fractions of complete area, not independent weather-event counts.'
        daily_files=[];qa=[];global_day=0;previous_hour=None
        for panel_info in support['panels']:
            year=int(panel_info['year']);panel=read(checked(panel_info['description'],panel_info['sha256'],run))
            source=checked(panel['data'],panel['data_sha256'],run)
            accepted_path=checked(registry[year]['counts']['path'],registry[year]['counts']['sha256'],run)
            local_path=data/f'daily_{year}.nc'
            raw_month=np.zeros((12,3,3,n,4),np.int32)
            with Dataset(source) as ds,Dataset(local_path,'w') as dst:
                ds.set_auto_mask(False)
                hours=np.asarray(ds['utc_hours'][:]);assert np.array_equal(ds['flat_index'][:],flat)
                assert np.all(np.diff(hours)==1) and (hours[0]+8)%24==0
                assert previous_hour is None or hours[0]==previous_hour+1
                previous_hour=int(hours[-1]);nd=len(hours)//24
                dates=(hours[::24]+8).astype('datetime64[h]').astype('datetime64[D]');months=pd.DatetimeIndex(dates).month.to_numpy()
                assert str(dates[0])==f'{year}-01-01' and str(dates[-1])==f'{year}-12-31'
                allowed=accepted_hours(hours,qc)
                dst.createDimension('day',nd);dst.createDimension('cell',n);dst.createDimension('utci',3);dst.createDimension('ta',3)
                dst.createVariable('day_since_epoch','i4',('day',))[:]=dates.astype(np.int32)
                dst.createVariable('cell_index','i4',('cell',))[:]=indices
                dst.createVariable('valid_hours','u1',('day','cell'),zlib=True,complevel=4,chunksizes=(7,256),fill_value=255)
                for key in ['utci_hours','temperature_hours']:
                    dst.createVariable(key,'u1',('day','cell','utci' if key=='utci_hours' else 'ta'),zlib=True,complevel=4,chunksizes=(7,256,3),fill_value=255)
                dst.createVariable('hit_hours','u1',('day','cell','utci','ta'),zlib=True,complevel=4,chunksizes=(7,256,3,3),fill_value=255)
                for key in ['temperature_max_c','utci_max_c']:
                    dst.createVariable(key,'f8',('day','cell'),zlib=True,complevel=4,chunksizes=(7,256),fill_value=np.nan)
                dst.thresholds_c=json.dumps(cfg['utci_targets_c']);dst.source_panel_sha256=panel['data_sha256'];dst.support_sha256=digest(support_path)
                dst.raw_counts='All source-QC accepted joint hours retained even on incomplete days; formal daily flags require valid_hours=24. Maxima are NaN on incomplete days.'
                for a in range(0,nd,protocol['block_days']):
                    b=min(a+protocol['block_days'],nd);start=a*24;stop=b*24
                    t=np.asarray(ds['temperature_c'][start:stop,:])[:,selected];u=np.asarray(ds['utci_c'][start:stop,:])[:,selected]
                    v=np.isfinite(t)&np.isfinite(u)&allowed[start:stop,None]
                    vc,hu,ta,hh,tm,um=aggregate_hours(t,u,v,cfg['utci_targets_c']);complete=vc==24
                    for key,arr in [('valid_hours',vc),('utci_hours',hu),('temperature_hours',ta),('hit_hours',hh),('temperature_max_c',tm),('utci_max_c',um)]:dst[key][a:b]=arr
                    valid_total+=complete.sum(0,dtype=np.int32)
                    primary=None
                    for i in range(3):
                        for j in range(3):
                            fields=daily_fields(vc,hu[:,:,i],ta[:,:,j],hh[:,:,i,j])
                            accum[i,j]+=fields.sum(0,dtype=np.int64)
                            hs=states(vc,hu[:,:,i],ta[:,:,j],hh[:,:,i,j])
                            for month in np.unique(months[a:b]):
                                take=months[a:b]==month
                                monthly[month-1,i,j]+=fields[take].sum(0,dtype=np.int64)
                                for k,part in enumerate(hs):raw_month[month-1,i,j,:,k]+=part[take].sum(0,dtype=np.int32)
                            if i==1 and j==1:primary=fields
                    for month in np.unique(months[a:b]):valid_month[month-1]+=complete[months[a:b]==month].sum(0,dtype=np.int32)
                    heat=(hu[:,:,1]>0)&complete;captured=(hh[:,:,1,1]>0)&complete;allmiss=heat&~captured
                    dayindex=dates[a:b].astype(np.int64)
                    heatruns.feed(heat,captured,complete,dayindex);missruns.feed(allmiss,np.zeros_like(allmiss),complete,dayindex)

                    gc=[primary[:,:,k] for k in [7,8,9,10,11,0,1,2,3,4,5,6]]
                    gc += [np.where(complete,um,0),np.where(complete,tm,0)]
                    numerators=weighted(wm,np.stack(gc,axis=-1))
                    denominator=(wm@complete.T).T
                    public=np.divide(numerators,denominator[:,:,None],out=np.full_like(numerators,np.nan),where=denominator[:,:,None]>0)
                    lo=global_day+a;hi=global_day+b
                    geods['day_since_epoch'][lo:hi]=dayindex
                    geods['values'][lo:hi]=public;geods['complete_area_fraction'][lo:hi]=denominator
                    run.guard.check()
            with np.load(accepted_path) as z:
                assert np.array_equal(z['cell_indices'],indices)
                original=z['counts_HLFC']
                np.testing.assert_array_equal(raw_month.transpose(1,2,0,3,4),original[:,:,1:13])
                np.testing.assert_array_equal(raw_month.sum(0),original[:,:,0])
                primary_raw=raw_month[:,1,1].sum(0)
            qa.append(dict(year=year,all_nine_threshold_monthly_and_annual_grid_counts_exact=True,
                           heat_hours=int(primary_raw[:,:2].sum()),calendar_days=nd))
            daily_files.append(dict(year=year,path=str(local_path),sha256=digest(local_path)))
            global_day+=nd;geods.sync();logging.info('Daily reconstruction verified %s',year);print(f'{year}: all 9 threshold counts verified; daily series and runs accumulated',flush=True)
        geods.close();geods=None
        assert global_day==7305
        for tracker in [heatruns,missruns]:tracker.finish()
        assert np.array_equal(heatruns.all_heat,accum[1,1,:,0])
        assert np.array_equal(missruns.all_heat,accum[1,1,:,1])
        for tracker in [heatruns,missruns]:
            lengths,counts=tracker.exact()
            np.testing.assert_array_equal(lengths.astype(np.int64)@counts.astype(np.int64)+tracker.censored[:,1],tracker.all_heat)
        grid_stats=data/'grid_daily_statistics.npz'
        np.savez_compressed(grid_stats,cell_indices=indices,area_m2=area,complete_days=valid_total,complete_month_days=valid_month,
            daily_stats=accum,fields=np.array(STAT_FIELDS))
        tables=[]
        def save(name,rows):
            path=out/name;pd.DataFrame(rows).to_csv(path,index=False,encoding='utf-8-sig');tables.append(path)
        summaries=weighted(wm,accum);valid_geo=wm@valid_total;rows=[]
        for i,utci in enumerate(cfg['utci_targets_c']):
            for j,threshold in enumerate(cfg['temperature_thresholds_c']):
                for g,place in enumerate(meta.to_dict('records')):
                    rows.append(dict(**place,utci_c=utci,temperature_c=threshold,**ratios(summaries[i,j,g],valid_geo[g])))
        save('geography_daily_nine_thresholds.csv',rows)
        rows=[]
        for month in range(12):
            values=weighted(wm,monthly[month]);vd=wm@valid_month[month]
            for i,utci in enumerate(cfg['utci_targets_c']):
                for j,threshold in enumerate(cfg['temperature_thresholds_c']):
                    for g,place in enumerate(meta.to_dict('records')):
                        rows.append(dict(**place,month=month+1,utci_c=utci,temperature_c=threshold,**ratios(values[i,j,g],vd[g])))
        save('geography_monthly_daily_nine_thresholds.csv',rows)
        run_paths=[];run_rows=[];hist_rows=[];grid_features=[]
        for kind,tracker in [('heat_occurrence_days',heatruns),('all_heat_hours_missed_days',missruns)]:
            lengths,counts=tracker.exact();path=data/f'{kind}_exact_runs.npz'
            np.savez_compressed(path,lengths_days=lengths,grid_run_counts=counts,grid_censored_runs=tracker.censored,grid_all_days=tracker.all_heat)
            run_paths.append(path)
            hist=(wm@counts.T);cut=wm@tracker.censored
            total_days=lengths.astype(np.int64)@counts.astype(np.int64)
            multi_days=lengths[lengths>=2].astype(np.int64)@counts[lengths>=2].astype(np.int64)
            q50=np.full(n,np.nan);q90=np.full(n,np.nan)
            cumulative=np.cumsum(counts,axis=0,dtype=np.int64);total_count=cumulative[-1];present=total_count>0
            for p,dest in [(.5,q50),(.9,q90)]:
                index=np.argmax(cumulative>=total_count[None,:]*p,axis=0);dest[present]=lengths[index[present]]
            grid_features.append(dict(kind=kind,run_count=counts.sum(0,dtype=np.int64),complete_run_days=total_days,
                fraction_days_in_multiday_runs=np.divide(multi_days,total_days,out=np.full(n,np.nan),where=total_days>0),
                median_run_days=q50,p90_run_days=q90,censored_runs=tracker.censored[:,0],censored_days=tracker.censored[:,1]))
            for g,place in enumerate(meta.to_dict('records')):
                h=hist[g];total=float(h.sum());days=float(h@lengths)
                def fraction(k):return float(h[lengths>=k]@lengths[lengths>=k]/days) if days else np.nan
                qs={}
                for p,label in [(.5,'median'),(.9,'p90'),(.95,'p95')]:
                    qs[label+'_run_days']=int(lengths[np.searchsorted(np.cumsum(h),p*total)]) if total else np.nan
                run_rows.append(dict(**place,kind=kind,weighted_complete_runs=total,weighted_complete_run_days=days,
                    mean_run_days=days/total if total else np.nan,**qs,
                    fraction_days_in_runs_ge2=fraction(2),fraction_days_in_runs_ge3=fraction(3),
                    fraction_days_in_runs_ge7=fraction(7),fraction_days_in_runs_ge14=fraction(14),
                    weighted_censored_runs=float(cut[g,0]),weighted_censored_days=float(cut[g,1])))
                for length,count in zip(lengths,h):
                    if count>0:hist_rows.append(dict(**place,kind=kind,days=int(length),weighted_count=float(count)))
        save('geography_day_run_summary.csv',run_rows);save('geography_exact_day_run_distributions.csv',hist_rows)
        with np.load(space['arrays']) as z:
            latitude=z['latitude'][flat[indices]//len(z['longitude'])];longitude=z['longitude'][flat[indices]%len(z['longitude'])]
        gridframe=pd.DataFrame(dict(cell_index=indices,latitude=latitude,longitude=longitude,area_m2=area,
            complete_day_fraction=valid_total/7305,heat_days=accum[1,1,:,0],all_heat_missed_days=accum[1,1,:,1],
            fraction_heat_days_all_heat_missed=np.divide(accum[1,1,:,1],accum[1,1,:,0],out=np.full(n,np.nan),where=accum[1,1,:,0]>0)))
        for feature in grid_features:
            for key,value in feature.items():
                if key!='kind':gridframe[feature['kind']+'_'+key]=value
        save('grid_daily_primary.csv.gz',gridframe);meta['area_m2']=geoarea;save('geographies.csv',meta)
        quality=dict(mean_complete_day_fraction=float(valid_total@area/(area.sum()*7305)),
                     grid_complete_day_fraction_quantiles=np.quantile(valid_total/7305,[0,.1,.5,.9,1]).tolist(),
                     primary_excluded_incomplete_heat_hours_area_mean=float(summaries[1,1,0,-1]),
                     primary_used_heat_hours_area_mean=float(summaries[1,1,0,7]))
        summary_path=out/'summary.json'
        write_json(summary_path,dict(status='computed_pending_independent_daily_audit',run_id=run.id,protocol=protocol,
            hourly_analysis=str(hourly_path),support=str(support_path),support_sha256=digest(support_path),
            source_quality_sha256=qc['_sha256'],cells=n,cities=ng-1,calendar_days=global_day,
            annual_checks=qa,daily_grid_files=daily_files,geography_daily=str(geo_path),grid_statistics=str(grid_stats),
            exact_run_files=[str(p) for p in run_paths],tables=[str(p) for p in tables],quality=quality,
            main_denominators='Daily hourly quantities retain simultaneous classification. Target-day fractions divide by days with >=1 UTCI target hour; run-day fractions divide by days in complete runs. All aggregates use fixed area weights. No independent-regional-event interpretation.'))
        for path in [geo_path,grid_stats,*run_paths,*[Path(p['path']) for p in daily_files],*tables,summary_path]:run.output(path)
        run.guard.check();run.finish();print(str(summary_path),flush=True)
    except BaseException as error:
        if geods is not None:geods.close()
        run.finish(error);raise


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO)
    main()
