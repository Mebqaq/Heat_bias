import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import sys,json,argparse
from pathlib import Path
import pandas as pd,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from heat_bias.project import ROOT,Run,read_config,write_json,digest,publish


def main():
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);args=p.parse_args()
    run=Run('results4_weather_composition_summary',read_config());out=ROOT/'results/results4/combination_summaries'/run.id;out.mkdir(parents=True)
    try:
        folder=args.folder.resolve();run.input(folder/'summary.json')
        summary=json.loads((folder/'summary.json').read_text(encoding='utf-8'))
        run.input(Path(summary['combination_table']));a=pd.read_csv(summary['combination_table'],dtype={'code':str})
        queries={
            'air_below30_c':a.air_upper_c<=30,'air_below32_c':a.air_upper_c<=32,
            'vapour_below10_hpa':a.vapour_upper_hpa<=10,'vapour_below20_hpa':a.vapour_upper_hpa<=20,
            'vapour_atleast30_hpa':a.vapour_lower_hpa>=30,
            'wind_below2_m_s':a.wind_upper_m_s<=2,'wind_atleast5_m_s':a.wind_lower_m_s>=5,
            'radiant_difference_below0_c':a.radiant_upper_c<=0,
            'radiant_difference_atleast20_c':a.radiant_lower_c>=20,
            'radiant_difference_atleast30_c':a.radiant_lower_c>=30,
            'vapour_below20_and_radiant_atleast20':(a.vapour_upper_hpa<=20)&(a.radiant_lower_c>=20),
            'vapour_atleast30_and_radiant_below20':(a.vapour_lower_hpa>=30)&(a.radiant_upper_c<=20),
            'vapour_atleast30_and_radiant_atleast20':(a.vapour_lower_hpa>=30)&(a.radiant_lower_c>=20),
            'vapour_below10_and_radiant_below0':(a.vapour_upper_hpa<=10)&(a.radiant_upper_c<=0),
            'vapour_below10_and_wind_atleast5':(a.vapour_upper_hpa<=10)&(a.wind_lower_m_s>=5)}
        keys=['code','name','state'];result=a.groupby(keys,sort=False).hours_area_mean.sum().rename('environment_hours_area_mean').to_frame()
        for name,take in queries.items():
            v=a.loc[take].groupby(keys,sort=False).hours_area_mean.sum().reindex(result.index,fill_value=0)
            result[name+'_fraction']=v/result.environment_hours_area_mean
        path=out/'weather_composition_features.csv';result.reset_index().to_csv(path,index=False);run.output(path)
        marginals=[]
        for prefix,unit in [('air','c'),('vapour','hpa'),('wind','m_s'),('radiant','c')]:
            lower,upper=prefix+'_lower_'+unit,prefix+'_upper_'+unit
            z=a.groupby(keys+[lower,upper],sort=False).hours_area_mean.sum().reset_index()
            z['fraction_of_environment_state']=z.hours_area_mean/z.groupby(keys).hours_area_mean.transform('sum')
            z['variable']=prefix;z=z.rename(columns={lower:'lower',upper:'upper'});marginals.append(z)
        path2=out/'geography_weather_marginals.csv';pd.concat(marginals,ignore_index=True).to_csv(path2,index=False);run.output(path2)

        strata=a.groupby(keys+['air_lower_c','air_upper_c','vapour_lower_hpa','vapour_upper_hpa','radiant_lower_c','radiant_upper_c'],sort=False).hours_area_mean.sum().reset_index()
        strata['fraction_within_state_and_air_interval']=strata.hours_area_mean/strata.groupby(keys+['air_lower_c','air_upper_c']).hours_area_mean.transform('sum')
        path3=out/'geography_vapour_radiation_by_air_interval.csv.gz';strata.to_csv(path3,index=False);run.output(path3)
        airkeys=keys+['air_lower_c','air_upper_c']
        air_summary=a.groupby(airkeys,sort=False).hours_area_mean.sum().rename('environment_hours_area_mean').to_frame()
        for name,take in queries.items():
            if name.startswith('air_'):continue
            v=a.loc[take].groupby(airkeys,sort=False).hours_area_mean.sum().reindex(air_summary.index,fill_value=0)
            air_summary[name+'_fraction']=v/air_summary.environment_hours_area_mean
        path4=out/'geography_composition_features_by_air_interval.csv';air_summary.reset_index().to_csv(path4,index=False);run.output(path4)
        descriptor=out/'summary.json';write_json(descriptor,dict(status='descriptive_composition_computed',run_id=run.id,
              source=str(folder/'summary.json'),features=str(path),marginals=str(path2),air_conditioned_composition=str(path3),air_interval_features=str(path4),
              interpretation='Slices describe shares of finite-environment original-event area-hours. They are not independent weather classes or probabilities among all cold-air hours; slices overlap.'))
        run.output(descriptor);run.finish();publish(ROOT/'results/results4/composition_current.json',descriptor,run,status='computed_composition_summary')
        print(str(descriptor),flush=True)
    except BaseException as e:run.finish(e);raise


if __name__=='__main__':main()
