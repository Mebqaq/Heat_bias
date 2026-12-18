import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import sys,json,tomllib,logging,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from netCDF4 import Dataset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from heat_bias.project import load_generated
from heat_bias.project import ROOT,Run,read_config,write_json,digest,publish
from heat_bias.source_qc import read_policy,accepted_hours
from heat_bias.temporal import FIELDS


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def quantile(values,weights,q):
    order=np.argsort(values,kind='stable')
    return float(np.asarray(values)[order][np.searchsorted(np.cumsum(np.asarray(weights)[order]),q*np.sum(weights))])


def complete_spells(t,u,valid,hours):
    heat=(u>=35)&valid
    transitions=np.diff(np.r_[False,heat,False].astype(np.int8))
    starts=np.flatnonzero(transitions==1);ends=np.flatnonzero(transitions==-1)
    rows=[]; stats=np.zeros((6,len(FIELDS)),np.int64);censored=np.zeros(3,np.int64)
    for start,end in zip(starts,ends):
        length=int(end-start)
        seen=np.flatnonzero(t[start:end]>=35)
        hits=len(seen)
        if start==0 or end==len(heat) or not valid[start-1] or not valid[end]:
            censored += [1,length,hits]
            continue
        delay=int(seen[0]) if hits else 0
        tail=length-1-int(seen[-1]) if hits else 0
        internal=length-hits-delay-tail if hits else 0
        bit=t[start:end]>=35
        runs=int(np.count_nonzero(np.diff(np.r_[False,bit,False].astype(np.int8))==1))
        b=0 if length==1 else 1 if length==2 else 2 if length<6 else 3 if length<12 else 4 if length<24 else 5
        stats[b]+=[1,length,hits,int(hits==0),int(hits==length),int(0<hits<length),delay,tail,internal,int(delay>0),int(tail>0),int(internal>0),runs]
        rows.append(dict(start_index=int(start),end_index=int(end),duration=length,hits=hits,
            status='whole_miss' if hits==0 else 'full_capture' if hits==length else 'partial_capture',
            onset_delay=delay,end_loss=tail,internal_miss=internal,
            onset_hour=int((hours[start]+8)%24),utci_peak=float(u[start:end].max()),
            temperature_peak=float(t[start:end].max()),captured_fraction=hits/length))
    return pd.DataFrame(rows),stats,censored


def select(case,protocol):
    focus=case.loc[case.duration.between(protocol['focus_min_hours'],protocol['focus_max_hours'])].copy()
    focus=focus.sort_values(['duration','start_index','cell']).reset_index(drop=True)
    totals=focus.groupby('status').area_m2.sum()
    dominant=totals.idxmax()
    pool=focus.loc[(focus.status==dominant)&(focus.city_area_fraction>=protocol['representative_minimum_city_area_fraction'])].copy()
    if pool.empty: raise ValueError('No representative with a meaningful city overlap')
    columns=['duration','onset_hour','utci_peak','temperature_peak','captured_fraction']
    distance=np.zeros(len(pool)); targets={}
    for column in columns:
        v=pool[column].to_numpy();w=pool.area_m2.to_numpy()
        median=quantile(v,w,.5)
        scale=max(quantile(v,w,.75)-quantile(v,w,.25),1e-6)
        distance += np.abs(v-median)/scale
        targets[column]=dict(weighted_median=median,iqr=scale)
    pool['typical_distance']=distance
    chosen=pool.sort_values(['typical_distance','area_m2','start_index','cell'],ascending=[True,False,True,True]).iloc[0]
    cdf=np.cumsum(focus.area_m2.to_numpy()); count=protocol['display_spells_per_city']
    ix=np.searchsorted(cdf,(np.arange(count)+.5)/count*cdf[-1])
    if len(np.unique(ix))!=count:
        rng=np.random.default_rng(protocol['sampling_seed'])
        ix=rng.choice(len(focus),count,replace=False,p=focus.area_m2.to_numpy()/cdf[-1])

    trace_index=int(chosen.name)
    if trace_index not in ix:
        replace=int(np.argmin(abs(focus.loc[ix,'duration'].to_numpy()-chosen.duration)))
        ix[replace]=trace_index
    sample=focus.loc[ix].sort_values(['duration','start_index','cell']).copy()
    if len(sample)!=count or sample.spell_id.duplicated().any(): raise AssertionError('Duplicate illustrative spells')
    sample['display_row']=np.arange(1,count+1)
    sample['is_reference']=sample.spell_id==chosen.spell_id
    return focus,sample,chosen,dict(dominant_class=dominant,targets=targets,selection_criterion=protocol['representative'])


def main():
    cfg=read_config();config_path=ROOT/'config/results3_figure.toml'
    protocol=tomllib.loads(config_path.read_text(encoding='utf-8'))
    run=Run('results3_case_processes',cfg)
    output=ROOT/'results/results3/cases'/run.id;output.mkdir(parents=True)
    data_dir=ROOT/'data/processed/results3_cases'/run.id;data_dir.mkdir(parents=True)
    try:
        run.input(config_path);shutil.copyfile(config_path,run.directory/'results3_figure.toml')
        analysis=load_generated('results/results3/current.json', cfg, run).parent;accept=load_json(analysis/'acceptance.json')
        assert accept['status']=='accepted_exploratory_temporal_structure' and accept['analysis_sha256']==digest(analysis/'summary.json')
        summary=load_json(analysis/'summary.json');support_path=ROOT/summary['protocol']['support']
        support=load_json(support_path);space=load_json(support['spatial']);qc=read_policy()
        assert digest(Path(qc['_path']))==support['source_qc_sha256']
        for p in [analysis/'acceptance.json',analysis/'summary.json',Path(summary['grid_arrays']),support_path,Path(support['arrays']),Path(support['spatial']),Path(space['arrays']),Path(space['overlap']),Path(qc['_path'])]:run.input(p)
        with np.load(support['arrays']) as z: selected=z['selected'];flat=z['flat_indices']
        with np.load(space['arrays']) as z:
            latitude=z['latitude'][flat//len(z['longitude'])];longitude=z['longitude'][flat%len(z['longitude'])]
        overlap=pd.read_csv(space['overlap'],dtype={'city_code':str})
        overlap=overlap.loc[overlap.city_code.isin([x['code'] for x in protocol['cases']])&selected[overlap.cell.to_numpy()]]
        overlap=overlap.groupby(['city_code','cell'],as_index=False).area_m2.sum()
        cells=np.sort(overlap.cell.unique());n=len(cells)
        values_t=[];values_u=[];times=[]
        for item in support['panels']:
            path=Path(item['description']);run.input(path);assert digest(path)==item['sha256']
            panel=load_json(path);path=Path(panel['data']);run.input(path)
            assert run.record['inputs'][-1]['sha256']==panel['data_sha256']
            with Dataset(path) as ds:
                ds.set_auto_mask(False)
                assert np.array_equal(ds['flat_index'][:],flat)
                h=np.asarray(ds['utc_hours'][:]);t=np.empty((len(h),n));u=np.empty_like(t)
                for block in np.unique(cells//256):
                    lo=int(block*256);hi=min(lo+256,len(flat));cols=np.flatnonzero(cells//256==block)
                    t[:,cols]=ds['temperature_c'][:,lo:hi][:,cells[cols]-lo]
                    u[:,cols]=ds['utci_c'][:,lo:hi][:,cells[cols]-lo]
            values_t.append(t);values_u.append(u);times.append(h)
            run.guard.check();print(f'{item["year"]}: extracted {n} actual city grids',flush=True)
        t=np.concatenate(values_t);u=np.concatenate(values_u);hours=np.concatenate(times)
        assert np.all(np.diff(hours)==1)
        del values_t,values_u
        valid=np.isfinite(t)&np.isfinite(u)&accepted_hours(hours,qc)[:,None]
        arrays=data_dir/'hourly_case_grids.npz'
        np.savez_compressed(arrays,temperature_c=t,utci_c=u,valid=valid,utc_hours=hours,cells=cells,latitude=latitude[cells],longitude=longitude[cells])
        with np.load(summary['grid_arrays']) as z:
            expected=z['spell_stats'];expected_censor=z['censored_spells'];positions=z['cell_indices']
        stats_by_cell={};event_by_cell={};all_rows=[]
        for j,cell in enumerate(cells):
            events,stat,cut=complete_spells(t[:,j],u[:,j],valid[:,j],hours)
            index=int(np.searchsorted(positions,cell));assert positions[index]==cell
            np.testing.assert_array_equal(stat,expected[:,index,:]);np.testing.assert_array_equal(cut,expected_censor[index])
            events['cell']=int(cell);events['column']=j
            event_by_cell[int(cell)]=events;stats_by_cell[int(cell)]=stat
        selected_summary=[];sample_rows=[];trace_rows=[];all_events=[];mask_rows=[]
        city_stats=pd.read_csv(analysis/'city_complete_spells_primary.csv',dtype={'code':str});run.input(analysis/'city_complete_spells_primary.csv')
        for case in protocol['cases']:
            pieces=overlap.loc[overlap.city_code==case['code']];cityarea=float(pieces.area_m2.sum())
            local=[]
            for row in pieces.itertuples():
                events=event_by_cell[int(row.cell)].copy();events['area_m2']=float(row.area_m2)
                events['city_area_fraction']=float(row.area_m2/cityarea);local.append(events)
            local=pd.concat(local,ignore_index=True);local['code']=case['code'];local['name']=case['name']
            local['spell_id']=[f'{case["code"]}_{c}_{s}' for c,s in zip(local.cell,local.start_index)]
            local['start_beijing']=(hours[local.start_index.to_numpy()]+8).astype('datetime64[h]').astype(str)
            all_events.append(local)
            computed=sum(stats_by_cell[int(r.cell)]*float(r.area_m2/cityarea) for r in pieces.itertuples())
            old=city_stats.loc[(city_stats.code==case['code'])&(city_stats.duration_bin=='6-11')].iloc[0]
            np.testing.assert_allclose(computed[3],old[FIELDS].to_numpy(float),rtol=2e-13,atol=1e-10)
            focus,sample,chosen,selection=select(local,protocol)
            sample_rows.append(sample)
            for row in sample.itertuples():
                for elapsed,k in enumerate(range(row.start_index,row.end_index)):
                    mask_rows.append(dict(code=case['code'],name=case['name'],display_row=row.display_row,spell_id=row.spell_id,cell=row.cell,elapsed_hour=elapsed,utci_c=float(u[k,row.column]),temperature_c=float(t[k,row.column]),captured=bool(t[k,row.column]>=35),is_reference=bool(row.is_reference)))
            day=int(chosen.start_index)-int(chosen.onset_hour)
            indices=np.arange(day,day+25);assert indices.min()>=0 and indices.max()<len(hours)
            j=int(chosen.column)
            for k in indices:
                trace_rows.append(dict(code=case['code'],name=case['name'],cell=int(chosen.cell),
                    latitude=float(latitude[int(chosen.cell)]),longitude=float(longitude[int(chosen.cell)]),
                    spell_id=chosen.spell_id,beijing_datetime=str(np.datetime64(int(hours[k]+8),'h')),
                    beijing_hour=int(k-day),temperature_c=float(t[k,j]),utci_c=float(u[k,j]),valid=bool(valid[k,j]),
                    in_reference_spell=bool(chosen.start_index<=k<chosen.end_index)))
            selected_summary.append(dict(**case,city_area_m2=cityarea,city_grids=len(pieces),all_complete_spells=len(local),
                focused_complete_spells=len(focus),focused_weighted_count=float(computed[3,0]),
                focused_whole_miss_fraction=float(computed[3,3]/computed[3,0]),
                focused_partial_capture_fraction=float(computed[3,5]/computed[3,0]),
                representative=chosen.to_dict(),selection=selection,
                displayed_whole_miss_fraction=float((sample.status=='whole_miss').mean())))
        outputs=[arrays]
        for name,frame in [('all_city_complete_spells.csv.gz',pd.concat(all_events)),('display_spells.csv',pd.concat(sample_rows)),('display_hourly_states.csv',pd.DataFrame(mask_rows)),('reference_hourly_curves.csv',pd.DataFrame(trace_rows)),('city_grid_weights.csv',overlap)]:
            path=output/name;frame.to_csv(path,index=False,encoding='utf-8-sig');outputs.append(path)
        report=output/'selection.json'
        write_json(report,dict(status='accepted_city_process_extraction',run_id=run.id,analysis=str(analysis),protocol=protocol,
            hourly_arrays=str(arrays),cases=selected_summary,
            checks=dict(all_46_grids_match_accepted_complete_and_censored_spell_stats=True,both_city_focus_statistics_match_accepted_tables=True,
                        unique_actual_spells=True,no_temperature_averaging=True,source_quality_exclusion_unchanged=True),
            interpretation='City annotations summarize all grid spells with overlap-area weights. The 64 displayed rows are selected real grid spells, not independent regional weather events; one observed spell near weighted median characteristics is included and linked to the original hourly curve. No temperature smoothing or inferred clock repair.'))
        outputs.append(report)
        for path in outputs:run.output(path)
        run.guard.check();run.finish();publish(ROOT/'results/results3/cases/current.json',report,run)
        print(str(report),flush=True)
    except BaseException as error:
        run.finish(error);raise


if __name__=='__main__':
    logging.basicConfig(level=logging.INFO)
    main()
