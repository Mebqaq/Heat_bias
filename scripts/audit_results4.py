import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,argparse,sqlite3,tomllib
from pathlib import Path
import numpy as np,pandas as pd,thermofeel
from numpy.polynomial import Polynomial
from netCDF4 import Dataset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from heat_bias.project import ROOT,Run,read_config,write_json,digest,publish,source_fingerprint,validate_sources
from heat_bias.source_qc import accepted_hours,read_policy


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def verify_manifest(run_id):
    manifest=read(ROOT/'runs'/run_id/'manifest.json');assert manifest['status']=='completed'
    for o in manifest['outputs']:assert digest(Path(o['path']))==o['sha256'],o['path']


def formula_audit(run):
    pointer=read(ROOT/'results/results4/formula/current.json');source=Path(pointer['artifact']);info=read(source)
    run.input(source);verify_manifest(info['run_id'])
    responses=pd.read_csv(info['responses']);boundaries=pd.read_csv(info['boundaries'])
    expected=thermofeel.calculate_utci(responses.air_c.to_numpy()+273.15,responses.wind_m_s.to_numpy(),
        responses.air_c.to_numpy()+responses.radiant_difference_c.to_numpy()+273.15,ehPa=responses.vapour_hpa.to_numpy())-273.15
    np.testing.assert_allclose(responses.utci_c,expected,rtol=0,atol=2e-11)
    roots_checked=0;largest=0.
    for (t,e,v),a in responses.groupby(['air_c','vapour_hpa','wind_m_s'],sort=False):
        p=Polynomial.fit(a.radiant_difference_c,a.utci_c,6,domain=[-30,70])
        assert np.max(abs(p(a.radiant_difference_c)-a.utci_c))<2e-9
        for row in boundaries[(boundaries.air_c==t)&(boundaries.vapour_hpa==e)&(boundaries.wind_m_s==v)].itertuples():
            roots=(p-row.utci_target_c).roots()
            wanted=np.array(sorted(float(x.real) for x in roots if abs(x.imag)<1e-7 and -30-1e-7<=x.real<=70+1e-7))
            actual=np.asarray(json.loads(row.all_crossings_c))
            assert len(wanted)==len(actual),(row,wanted,actual)
            if len(wanted):largest=max(largest,float(np.max(abs(wanted-actual))));np.testing.assert_allclose(actual,wanted,rtol=0,atol=1e-6)
            roots_checked+=1
    acceptance=source.parent/'audits'/run.id/'acceptance.json'
    write_json(acceptance,dict(status='accepted_formula_boundaries',run_id=run.id,formula_summary=str(source),
               response_points_checked=len(responses),boundary_rows_checked=roots_checked,
               independent_method='degree6 polynomial recovery and all complex roots, independent of bracket scanning',
               maximum_root_difference_c=largest,kelvin_celsius_api_equivalence_verified=True))
    run.output(acceptance)
    return acceptance


def environmental_audit(run,folder):
    from audit_2021_time_alignment import grib_points,thermal_points
    from heat_bias.sources import PairedReader
    summary=read(folder/'summary.json');run.input(folder/'summary.json');verify_manifest(summary['run_id'])
    support=read(summary['support']);space=read(support['spatial'])
    with np.load(support['arrays']) as z:selected=z['selected'];flat=z['flat_indices'][selected];national=z['area_m2'][selected]
    with np.load(space['arrays']) as z:lat=z['latitude'];lon=z['longitude']
    yy,xx=np.divmod(flat,len(lon));n=len(flat)
    with np.load(summary['grid_statistics']) as z:
        sums=z['statistics'];fields=z['fields'].tolist();official=z['official_state_hours'];grades=z['grade_joint_counts'].reshape(4,4,n)
    with np.load(summary['joint_counts']) as z:counts=z['counts']
    with np.load(summary['consistent_joint_counts']) as z:consistent=z['counts']
    np.testing.assert_array_equal(counts.sum(2),sums[:,:,fields.index('environment_hours')])
    np.testing.assert_array_equal(consistent.sum(2),sums[:,:,fields.index('consistent_model_hours')])
    assert np.all(consistent<=counts)
    q=read_policy();fixed=np.unique(np.rint(np.linspace(0,n-1,12)).astype(int));independent=np.zeros((3,3,len(fixed),4),np.int64)
    for p in support['panels']:
        info=read(p['description'])
        with Dataset(info['data']) as ds:
            ds.set_auto_mask(False);t=np.asarray(ds['temperature_c'][:,np.flatnonzero(selected)[fixed]])
            u=np.asarray(ds['utci_c'][:,np.flatnonzero(selected)[fixed]])
            valid=np.isfinite(t)&np.isfinite(u)&accepted_hours(np.asarray(ds['utc_hours'][:]),q)[:,None]
        for i,ut in enumerate([32,35,38]):
            for j,at in enumerate([32,35,38]):
                hot=u>=ut;warm=t>=at
                for k,m in enumerate((hot&warm,hot&~warm,~hot&warm,~hot&~warm)):independent[i,j,:,k]+=(m&valid).sum(0)
        run.guard.check()
    for i in range(3):
        for j in range(3):
            expected=np.stack([grades[i+1:,j+1:,fixed].sum((0,1)),grades[i+1:,:j+1,fixed].sum((0,1)),
                               grades[:i+1,j+1:,fixed].sum((0,1)),grades[:i+1,:j+1,fixed].sum((0,1))],axis=-1)
            np.testing.assert_array_equal(expected,independent[i,j])
    print('Twelve full-period grids independently reclassified',flush=True)
    witness=pd.read_csv(summary['witness']);db=sqlite3.connect(Path(summary['environment_catalog']['database']).as_uri()+'?mode=ro',uri=True)
    reader=PairedReader(space['catalog'],read_config());raw_points=0;groups=0
    try:
        for day,frame in witness.groupby(witness.utc.str[:10],sort=True):
            positions=np.sort(frame.position.unique());la=lat[yy[positions]];lo=lon[xx[positions]]
            td=grib_points(db,day,168,la,lo)-273.15
            east=grib_points(db,day,165,la,lo);north=grib_points(db,day,166,la,lo)
            mr,_,_=thermal_points(db,day,yy[positions],xx[positions],lat,lon,read_config());mr-=273.15
            times,t,u=reader.read_day(np.datetime64(day));t=t[:,yy[positions],xx[positions]];u=u[:,yy[positions],xx[positions]]
            frame=frame.sort_values(['utc','position']);take=frame.environment_hour_read.to_numpy(bool)
            for name,values in [('air_c',t),('official_utci_c',u)]:np.testing.assert_allclose(frame[name],values.ravel(),equal_nan=True,rtol=0,atol=1e-10)
            for name,values in [('dewpoint_c',td),('wind_m_s',np.hypot(east,north)),('mrt_c',mr)]:
                np.testing.assert_allclose(frame.loc[take,name],values.ravel()[take],equal_nan=True,rtol=0,atol=1e-10)
            raw_points+=int(take.sum());groups+=1
            if groups%10==0:print(f'Independent raw meteorological dates checked {groups}',flush=True);run.guard.check()
    finally:reader.close();db.close()
    stats=pd.read_csv(folder/'geography_environment_summary.csv',dtype={'code':str});meta=pd.read_csv(folder/'geographies.csv',dtype={'code':str})
    combos=pd.read_csv(summary['combination_table'],dtype={'code':str});combos.set_index(['code','state','combination'],inplace=True);combos.sort_index(inplace=True)
    overlaps=pd.read_csv(space['overlap'],dtype={'city_code':str});mapping=np.full(len(selected),-1,int);mapping[np.flatnonzero(selected)]=np.arange(n)
    overlaps=overlaps[selected[overlaps.cell.to_numpy()]].copy();overlaps['position']=mapping[overlaps.cell.to_numpy()]
    numeric_cells=0;joint_cells=0;maximum_error=0.
    for geo in meta.itertuples():
        if geo.code=='ALL':idx=np.arange(n);w=national/national.sum()
        else:
            a=overlaps[overlaps.city_code==geo.code];idx=a.position.to_numpy();w=a.area_m2.to_numpy()/a.area_m2.sum()
        s=np.einsum('c,csk->sk',w,sums[idx]);o=np.einsum('c,cs->s',w,official[idx])
        b=np.einsum('c,csk->sk',w,counts[idx]);c=np.einsum('c,csk->sk',w,consistent[idx])
        for state,name in enumerate(('missed','false_positive','hit')):
            row=stats[(stats.code==geo.code)&(stats.state==name)].iloc[0];z=dict(zip(fields,s[state]));ne=z['environment_hours'];nv=z['model_valid_hours'];ns=z['consistent_model_hours']
            expected={'official_hours_area_mean':o[state],'environment_hours_area_mean':ne}
            def rat(x,y):return x/y if y>0 else np.nan
            expected.update(environment_coverage=rat(ne,o[state]),model_valid_fraction=rat(nv,ne),model_state_agreement_fraction=rat(ns,nv))
            for k in ('air_c','official_utci_c','vapour_hpa','wind_m_s','mrt_minus_air_c','relative_humidity_percent'):expected['mean_'+k]=rat(z[k],ne)
            for k in ('reconstruction_error_c','absolute_reconstruction_error_c','alternative_reconstruction_error_c','alternative_absolute_error_c','actual_model_utci_c','radiation_increment_c','vapour_increment_c','wind_increment_c'):expected['mean_'+k]=rat(z[k],nv)
            for k in ('no_radiation_label_flip_hours','reference_vapour_label_flip_hours','reference_wind_label_flip_hours'):expected[k.replace('_hours','_fraction_consistent')]=rat(z[k],ns)
            for k,v in expected.items():
                np.testing.assert_allclose(row[k],v,rtol=2e-12,atol=2e-11,equal_nan=True)
                if np.isfinite(v):maximum_error=max(maximum_error,float(abs(row[k]-v)))
                numeric_cells+=1
            if ne>0:
                a=combos.loc[(geo.code,name)]
                direct=np.zeros(b.shape[1]);direct[a.index.to_numpy(int)]=a.hours_area_mean.to_numpy()
                np.testing.assert_allclose(direct,b[state],rtol=2e-12,atol=2e-11)
                direct=np.zeros(c.shape[1]);direct[a.index.to_numpy(int)]=a.consistent_model_hours_area_mean.to_numpy()
                np.testing.assert_allclose(direct,c[state],rtol=2e-12,atol=2e-11)
                np.testing.assert_allclose(a.fraction_of_environment_state.to_numpy(),b[state,a.index.to_numpy(int)]/ne,rtol=2e-12,atol=2e-12)
                joint_cells+=len(a)
        run.guard.check()
    validate_sources(summary['raw_source_fingerprints'])
    path=folder/'acceptance.json';write_json(path,dict(status='accepted_full_environmental_exploration',run_id=run.id,analysis=str(folder/'summary.json'),
        full_period_independent_grid_positions=fixed.tolist(),independent_grid_hours=175320*len(fixed),
        raw_weather_dates_checked=groups,raw_weather_grid_hours_checked=raw_points,
        original_pair_and_raw_weather_values_independently_reread=True,all_358_geography_aggregations_verified=True,
        scalar_table_values_recomputed=numeric_cells,nonzero_geography_weather_combinations_checked=joint_cells,
        maximum_city_summary_absolute_difference=maximum_error,
        limitations='Full-domain source count equivalence is exact. Independent raw weather rereads cover40 predetermined dates and12 cells; not every raw field. '
        'Formula-vs-official residual retained, no independent external product validation or climate-causal attribution.'))
    run.output(path)
    return path


def main():
    p=argparse.ArgumentParser();p.add_argument('--environment',type=Path);args=p.parse_args()
    run=Run('results4_independent_audit',read_config())
    try:
        formula=formula_audit(run)
        environment=environmental_audit(run,args.environment.resolve()) if args.environment else None
        if environment:
            summary=read(environment.parent/'summary.json')
            descriptor=ROOT/'data/processed/results4'/run.id/'dataset.json'
            write_json(descriptor,dict(status='accepted_full_environmental_exploration',analysis=str(environment.parent/'summary.json'),
                                      acceptance=str(environment),grid_statistics=summary['grid_statistics'],joint_counts=summary['joint_counts'],
                                      consistent_joint_counts=summary['consistent_joint_counts']))
            run.output(descriptor)
        run.finish()
        publish(ROOT/'results/results4/formula/accepted.json',formula,run,status='accepted_formula_boundaries')
        if environment:

            publish(ROOT/'results/results4/current.json',environment,run,status='accepted_full_environmental_exploration',
                    analysis=str(environment.parent/'summary.json'),formula_acceptance=str(formula),dataset=str(descriptor))
        print('Independent Results4 checks completed',flush=True)
    except BaseException as e:
        if run.record['status']=='running':run.finish(e)
        raise


if __name__=='__main__':main()
