import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,tomllib,logging,shutil,time
from pathlib import Path
import numpy as np,pandas as pd
from netCDF4 import Dataset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from heat_bias.project import load_generated, annual_count_sources
from heat_bias.project import ROOT,Run,read_config,write_json,digest,open_pointer,source_fingerprint,validate_sources
from heat_bias.source_qc import read_policy,accepted_hours
from heat_bias.environment_stream import EnvironmentStream
from heat_bias.results4 import STATES,FIELDS,event_fields,state_index,combo_index
from analyze_results3 import geography,checked


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


class PanelDays:
    def __init__(self,support,selected,run):
        self.descriptions={};self.handles={};self.selected=selected
        for row in support['panels']:
            desc=read(checked(row['description'],row['sha256'],run))
            checked(desc['data'],desc['data_sha256'],run)
            self.descriptions[row['year']]=desc
            print(f"Verified paired source {row['year']}",flush=True)

    def day(self,day):
        hours=(np.datetime64(day,'D').astype('datetime64[h]').astype(np.int64)+np.arange(24))
        local=(hours+8).astype('datetime64[h]');years=local.astype('datetime64[Y]').astype(int)+1970
        t=np.full((24,self.selected.sum()),np.nan);u=t.copy()
        for year in np.unique(years):
            year=int(year)
            if year not in self.descriptions:continue
            if year not in self.handles:
                ds=Dataset(self.descriptions[year]['data']);ds.set_auto_mask(False);self.handles[year]=ds
            ds=self.handles[year];use=np.flatnonzero(years==year);idx=hours[use]-int(ds['utc_hours'][0])
            assert np.all(np.diff(idx)==1)
            assert np.array_equal(ds['utc_hours'][int(idx[0]):int(idx[-1])+1],hours[use])
            t[use]=ds['temperature_c'][int(idx[0]):int(idx[-1])+1,:][:,self.selected]
            u[use]=ds['utci_c'][int(idx[0]):int(idx[-1])+1,:][:,self.selected]
        for y in list(self.handles):
            if y<years.min():self.handles.pop(y).close()
        return hours,t,u

    def close(self):
        for ds in self.handles.values():ds.close()


def source_states(joint):

    result=np.zeros((3,3,joint.shape[-1],4),np.int64)
    for i in range(3):
        for j in range(3):
            h=joint[i+1:,j+1:].sum((0,1));l=joint[i+1:,:j+1].sum((0,1))
            f=joint[:i+1,j+1:].sum((0,1));c=joint[:i+1,:j+1].sum((0,1))
            result[i,j]=np.stack((h,l,f,c),axis=-1)
    return result


def combo_table(opts):
    fields=['air','vapour','wind','radiant'];units=['c','hpa','m_s','c']
    breaks=[opts['joint_air_breaks_c'],opts['joint_vapour_breaks_hpa'],opts['joint_wind_breaks_m_s'],opts['joint_radiant_breaks_c']]
    shape=[len(x)+1 for x in breaks];rows=[]
    for c in range(int(np.prod(shape))):
        pos=np.unravel_index(c,shape);r={'combination':c}
        for field,unit,b,index in zip(fields,units,breaks,pos):
            r[field+'_lower_'+unit]=b[index-1] if index else -np.inf
            r[field+'_upper_'+unit]=b[index] if index<len(b) else np.inf
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    cfg=read_config();run=Run('results4_environment_full',cfg)
    out=ROOT/'results/results4/environment'/run.id;out.mkdir(parents=True)
    data=ROOT/'data/interim/results4'/run.id;data.mkdir(parents=True)
    reader=env=None
    try:
        protocol=ROOT/'config/results4.toml';run.input(protocol);opts=tomllib.loads(protocol.read_text(encoding='utf-8'))
        shutil.copyfile(protocol,run.directory/'results4.toml')
        support_path=load_generated('data/processed/support_current.json', cfg, run);run.input(support_path);support=read(support_path)
        checked(support['arrays'],support['arrays_sha256'],run);space=read(checked(support['spatial'],support['spatial_sha256'],run))
        checked(space['arrays'],space['arrays_sha256'],run)
        with np.load(support['arrays']) as z:selected=z['selected'];flat=z['flat_indices'][selected];area=z['area_m2'][selected]
        with np.load(space['arrays']) as z:lat,lon=z['latitude'],z['longitude']
        yy,xx=np.divmod(flat,len(lon));n=len(flat)
        meta,wm,geoarea=geography(support,space,selected,run);assert n==14783 and len(meta)==358
        meta['area_m2']=geoarea
        catalog,_=open_pointer(ROOT/'data/catalog/environment_current.json',cfg,run);catalog=read(catalog)
        checked(catalog['database'],catalog['database_sha256'],run)
        qc=read_policy();checked(qc['_path'],support['source_qc_sha256'],run)
        reader=PanelDays(support,selected,run)
        env=EnvironmentStream(catalog['database'],lat,lon,yy,xx)
        paths=sorted(set(p[0] for p in env.db.execute('select distinct path from meteorology'))|set(p[0] for p in env.db.execute('select distinct path from mrt')))
        fingerprints=[source_fingerprint(Path(p)) for p in paths]
        expected=np.zeros((3,3,n,4),np.int64)
        for row in annual_count_sources(cfg, run):
            p=checked(row['counts']['path'],row['counts']['sha256'],run)
            with np.load(p) as z:
                assert np.array_equal(z['cell_indices'],np.flatnonzero(selected));expected+=z['counts_HLFC'][:,:,0]
        nc=len(combo_table(opts));counts=np.zeros((n,3,nc),np.uint32);consistent_counts=np.zeros_like(counts)
        sums=np.zeros((n,3,len(FIELDS)),float);joint=np.zeros((16,n),np.int64)
        month_counts=np.zeros((12,n,3),np.int32);annual=[];witness=[]
        witness_pos=np.unique(np.rint(np.linspace(0,n-1,12)).astype(int))
        total_events=finite_events=model_events=0;started=time.perf_counter();previous_month=None
        for date in np.arange(np.datetime64('2006-01-01'),np.datetime64('2026-01-01')):
            day=str(date);hours,t,u=reader.day(day)
            valid=np.isfinite(t)&np.isfinite(u)&accepted_hours(hours,qc)[:,None]
            gi=np.searchsorted([32.,35.,38.],u,side='right')*4+np.searchsorted([32.,35.,38.],t,side='right')
            cols=np.broadcast_to(np.arange(n),(24,n))
            joint+=np.bincount((gi*n+cols)[valid],minlength=16*n).reshape(16,n)
            state=state_index(t,u);event=valid&(state>=0);keep=event.any(1)
            total_events+=int(event.sum())
            if keep.any():
                dew=env.meteorology(day,168,keep)-273.15
                east=env.meteorology(day,165,keep);north=env.meteorology(day,166,keep)
                wind=np.hypot(east,north);mrt=env.radiant(day)
                hh,cc=np.nonzero(event);ss=state[event]
                values,finite,mvalid,consistent,e,delta=event_fields(t[event],u[event],dew[event],wind[event],mrt[event],opts)
                finite_events+=int(finite.sum());model_events+=int(mvalid.sum())
                keys=cc*3+ss
                for k in range(len(FIELDS)):
                    sums[:,:,k]+=np.bincount(keys,weights=values[:,k],minlength=n*3).reshape(n,3)
                combos,_=combo_index(t[event][finite],e[finite],wind[event][finite],delta[finite],opts)
                np.add.at(counts,(cc[finite],ss[finite],combos),1)
                np.add.at(consistent_counts,(cc[finite&consistent],ss[finite&consistent],combo_index(t[event][finite&consistent],e[finite&consistent],wind[event][finite&consistent],delta[finite&consistent],opts)[0]),1)

                np.add.at(month_counts[int(day[5:7])-1],(cc[finite],ss[finite]),1)
            if day[5:] in ('05-15','07-15'):
                for h in range(24):
                    for p in witness_pos:
                        r=dict(utc=f'{day}T{h:02d}:00:00',position=int(p),cell_index=int(np.flatnonzero(selected)[p]),
                               latitude=float(lat[yy[p]]),longitude=float(lon[xx[p]]),air_c=float(t[h,p]),official_utci_c=float(u[h,p]),
                               source_valid=bool(valid[h,p]),environment_hour_read=bool(keep[h]))
                        for field,arr in [('dewpoint_c',dew if keep.any() else None),('wind_m_s',wind if keep.any() else None),('mrt_c',mrt if keep.any() else None)]:
                            r[field]=float(arr[h,p]) if arr is not None and keep[h] else np.nan
                        witness.append(r)
            month=day[:7]
            if month!=previous_month:
                print(f'{month}: events={total_events:,}, decoded_messages={env.decoded_messages:,}, seconds={time.perf_counter()-started:.0f}',flush=True)
                previous_month=month;run.guard.check()
            if day[5:]=='12-31':
                snapshot=data/f'grid_statistics_through_{day[:4]}.npz'
                np.savez_compressed(snapshot,statistics=sums,grade_joint_counts=joint)
                run.output(snapshot);annual.append(dict(year=int(day[:4]),cumulative_events=total_events,cumulative_finite=finite_events))
        actual=source_states(joint.reshape(4,4,n));np.testing.assert_array_equal(actual,expected)
        np.testing.assert_array_equal(counts.sum(2),sums[:,:,FIELDS.index('environment_hours')])
        np.testing.assert_array_equal(consistent_counts.sum(2),sums[:,:,FIELDS.index('consistent_model_hours')])
        official=expected[1,1][:,[1,2,0]]
        np.testing.assert_array_equal(official.sum(),total_events)
        assert np.all(counts.sum(2)<=official)
        validate_sources(fingerprints)
        combined=data/'grid_environment_statistics.npz';np.savez_compressed(combined,statistics=sums,fields=np.array(FIELDS),
              official_state_hours=official,cell_indices=np.flatnonzero(selected),area_m2=area,latitude=lat[yy],longitude=lon[xx],
              grade_joint_counts=joint);run.output(combined)
        for name,arr in [('joint_weather_counts',counts),('joint_weather_consistent_model_counts',consistent_counts)]:
            p=data/(name+'.npz');np.savez_compressed(p,counts=arr);run.output(p)
        bins=combo_table(opts);bins.to_csv(out/'weather_intervals.csv',index=False);run.output(out/'weather_intervals.csv')
        meta.to_csv(out/'geographies.csv',index=False);run.output(out/'geographies.csv')
        witness_path=data/'independent_audit_witness.csv.gz';pd.DataFrame(witness).to_csv(witness_path,index=False);run.output(witness_path)
        gs=(wm@sums.reshape(n,-1)).reshape(358,3,len(FIELDS));go=wm@official
        rows=[]
        def ratio(a,b):return float(a/b) if b>0 else np.nan
        for g,geo in enumerate(meta.to_dict('records')):
            for s,state_name in enumerate(STATES):
                v=dict(zip(FIELDS,gs[g,s]));ne=v['environment_hours'];nv=v['model_valid_hours'];ns=v['consistent_model_hours']
                row=dict(**geo,state=state_name,official_hours_area_mean=float(go[g,s]),environment_hours_area_mean=ne,
                         environment_coverage=ratio(ne,go[g,s]),model_valid_fraction=ratio(nv,ne),
                         model_state_agreement_fraction=ratio(ns,nv),supersaturated_environment_fraction=ratio(v['supersaturated_environment_hours'],ne))
                for k in ('air_c','official_utci_c','vapour_hpa','wind_m_s','mrt_minus_air_c','relative_humidity_percent'):row['mean_'+k]=ratio(v[k],ne)
                for k in ('reconstruction_error_c','absolute_reconstruction_error_c','alternative_reconstruction_error_c','alternative_absolute_error_c',
                          'actual_model_utci_c','radiation_increment_c','vapour_increment_c','wind_increment_c'):row['mean_'+k]=ratio(v[k],nv)
                row['model_abs_error_gt1_fraction']=ratio(v['reconstruction_abs_error_gt1_hours'],nv)
                row['low_wind_clamped_fraction']=ratio(v['low_wind_clamped_hours'],nv)
                for k in ('no_radiation_label_flip_hours','reference_vapour_label_flip_hours','reference_wind_label_flip_hours'):row[k.replace('_hours','_fraction_consistent')]=ratio(v[k],ns)
                rows.append(row)
        path=out/'geography_environment_summary.csv';pd.DataFrame(rows).to_csv(path,index=False);run.output(path)
        tables=[]
        for s,state_name in enumerate(STATES):
            gc=wm@counts[:,s,:].astype(float);gm=wm@consistent_counts[:,s,:].astype(float)
            for g,geo in enumerate(meta.to_dict('records')):
                good=np.flatnonzero(gc[g]>0)
                if not len(good):continue
                a=bins.iloc[good].copy();a['code']=geo['code'];a['name']=geo['name'];a['state']=state_name
                a['hours_area_mean']=gc[g,good];a['fraction_of_environment_state']=gc[g,good]/gc[g].sum()
                a['consistent_model_hours_area_mean']=gm[g,good]
                a['consistent_model_fraction_of_combination']=gm[g,good]/gc[g,good]
                tables.append(a)
        table=pd.concat(tables,ignore_index=True);p=out/'geography_weather_combinations.csv.gz';table.to_csv(p,index=False);run.output(p)
        top=table.sort_values('fraction_of_environment_state',ascending=False).groupby(['code','state'],sort=False).head(10)
        p=out/'geography_top10_weather_combinations.csv';top.to_csv(p,index=False);run.output(p)
        q=out/'nine_threshold_official_hours.csv';r=[]
        for i,ut in enumerate(cfg['utci_targets_c']):
            for j,at in enumerate(cfg['temperature_thresholds_c']):
                z=wm@expected[i,j]
                for g,geo in enumerate(meta.to_dict('records')):r.append(dict(**geo,utci_c=ut,air_threshold_c=at,hit=z[g,0],missed=z[g,1],false_positive=z[g,2],correct_rejection=z[g,3]))
        pd.DataFrame(r).to_csv(q,index=False);run.output(q)
        summary=out/'summary.json';write_json(summary,dict(status='computed_pending_independent_audit',run_id=run.id,
            protocol=str(protocol),support=str(support_path),environment_catalog=catalog,grid_count=n,city_count=357,
            geography_count=358,utc_start='2006-01-01T00',last_study_beijing_hour='2025-12-31T23',
            original_event_hours=total_events,finite_environment_event_hours=finite_events,valid_model_event_hours=model_events,
            all_nine_original_source_counts_exact_match=True,decoded_grib_messages=env.decoded_messages,read_mrt_days=env.mrt_days,
            raw_source_fingerprints=fingerprints,grid_statistics=str(combined),joint_counts=str(data/'joint_weather_counts.npz'),
            consistent_joint_counts=str(data/'joint_weather_consistent_model_counts.npz'),witness=str(witness_path),
            summary_table=str(path),combination_table=str(out/'geography_weather_combinations.csv.gz'),
            annual_progress=annual,elapsed_main_seconds=time.perf_counter()-started,
            interpretation='Original UTCI defines labels. No weather sampling; all original 35/35 events on all fixed grids. Tables use area-time pooling. '
            'Raw finite environment summaries include formula-invalid cases; model diagnostics use the declared valid domain and clamp wind below0.5m/s. '
            'Single-input substitution changes overlap, are not additive attribution and are summarized separately from original source labels. '
            'No environmental correct-rejection baseline, no inference, no Figure4 or manuscript.'))
        run.output(summary);run.finish();print(str(summary),flush=True)
    except BaseException as e:
        run.finish(e);raise
    finally:
        if reader:reader.close()
        if env:env.close()


if __name__=='__main__':main()
