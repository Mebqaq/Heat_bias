import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import json
import logging
from pathlib import Path
import shutil
import sys
import tomllib
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from heat_bias.project import ROOT,Run,read_config,open_pointer,digest,write_json,publish
from heat_bias.trend_core import annual_hac,holm_fixed_family


def main():
    cfg=read_config();run=Run('annual_trends',cfg)
    try:
        options_path=ROOT/'config/trends.toml'
        options=tomllib.loads(options_path.read_text(encoding='utf-8'))
        if options['schema_version']!=1 or options['method']!='annual_ols_bartlett_hac' or options['minimum_years']!=20:
            raise ValueError('Unrecognized trend protocol')
        if options['primary_utci_c']!=cfg['primary_utci_c'] or options['primary_temperature_c']!=cfg['primary_temperature_c']:
            raise ValueError('Trend and study primary thresholds disagree')
        run.input(options_path);shutil.copyfile(options_path,run.directory/'trends.toml')
        support_path,_=open_pointer(ROOT/'data/processed/support_current.json',cfg,run)
        evaluation_acceptance_path,_=open_pointer(ROOT/'data/processed/evaluation_acceptance_current.json',cfg,run)
        evaluation_acceptance=json.loads(evaluation_acceptance_path.read_text(encoding='utf-8'))
        if (evaluation_acceptance['status']!='accepted_annual_evaluations'
                or evaluation_acceptance['support_sha256']!=digest(support_path)
                or evaluation_acceptance['years']!=list(range(cfg['start_year'],cfg['end_year']+1))):
            raise ValueError('Trends require independent acceptance of all fixed-support annual evaluations')
        support=json.loads(support_path.read_text(encoding='utf-8'))
        if digest(Path(support['cities']))!=support['cities_sha256']:raise ValueError('City eligibility changed')
        cities=pd.read_csv(support['cities'],dtype={'city_code':str})
        expected_geos={('national','ALL')}|{('city',row.city_code) for row in cities.itertuples() if row.eligible}
        expected_targets={(float(c),float(a)) for c in cfg['utci_targets_c'] for a in cfg['temperature_thresholds_c']}
        accepted_sources={item['year']:item for item in evaluation_acceptance['evaluation_sources']}
        frames=[];source_records=[]
        for year in range(cfg['start_year'],cfg['end_year']+1):
            description,_=open_pointer(ROOT/'data/processed'/f'evaluation_{year}.json',cfg,run)
            if (year not in accepted_sources or str(description)!=accepted_sources[year]['description']
                    or digest(description)!=accepted_sources[year]['sha256']):
                raise ValueError('Current evaluation is not the independently accepted output')
            meta=json.loads(description.read_text(encoding='utf-8'))
            if meta['year']!=year or meta['support_sha256']!=digest(support_path):raise ValueError('Year or fixed support mismatch')
            table=Path(meta['table'])
            if digest(table)!=meta['table_sha256']:raise ValueError('Evaluation table checksum mismatch')
            annual=pd.read_csv(table,dtype={'code':str})
            annual=annual.loc[annual['period_type']=='annual'].copy()
            if len(annual)!=len(expected_geos)*len(expected_targets) or annual.duplicated(['geography','code','utci_target_c','temperature_threshold_c']).any():
                raise ValueError(f'Annual group count or identity error: {year}')
            if set(zip(annual['geography'],annual['code']))!=expected_geos:
                raise ValueError(f'Geographic eligibility changed: {year}')
            for _,subset in annual.groupby(['geography','code']):
                if set(zip(subset['utci_target_c'],subset['temperature_threshold_c']))!=expected_targets:
                    raise ValueError(f'Threshold combinations incomplete: {year}')
            if not np.allclose(annual['missed_share']+annual['false_share'],annual['disagreement_all_hours'],atol=1e-12,rtol=0):
                raise ValueError('Combined disagreement identity failed')
            frames.append(annual)
            source_records.append(dict(year=year,evaluation=str(description),sha256=digest(description)))
            run.guard.check()
        combined=pd.concat(frames,ignore_index=True)
        metrics=['heat_share','missed_share','miss_fraction','false_share','false_positive_rate','disagreement_all_hours','disagreement_union']
        keys=['geography','code','name','utci_target_c','temperature_threshold_c']
        results=[]
        for key,group in combined.groupby(keys,sort=True,dropna=False):
            group=group.sort_values('year')
            years=group['year'].to_numpy()
            if list(years)!=list(range(cfg['start_year'],cfg['end_year']+1)):
                raise ValueError(f'Duplicate or missing annual group: {key}')
            for metric in metrics:
                values=group[metric].to_numpy(dtype=float)
                computed=annual_hac(years,values,lag=options['hac_lags'],minimum_years=options['minimum_years'],confidence=options['confidence_level'])
                primary=(key[0]=='national' and key[3]==options['primary_utci_c'] and key[4]==options['primary_temperature_c'] and metric in options['primary_metrics'])
                row=dict(zip(keys,key));row.update(metric=metric,scope='primary_national' if primary else 'exploratory',
                                                    sample_mean_fraction=float(np.nanmean(values)) if np.isfinite(values).any() else np.nan,
                                                    p_holm=np.nan,**computed)
                results.append(row)
            run.guard.check()
        trend=pd.DataFrame(results)
        primary_rows=trend.index[trend['scope']=='primary_national'].tolist()
        if len(primary_rows)!=3 or set(trend.loc[primary_rows,'metric'])!=set(options['primary_metrics']):
            raise ValueError('Primary inference family is not exactly three metrics')
        trend.loc[primary_rows,'p_holm']=holm_fixed_family(trend.loc[primary_rows,'p_raw'].to_numpy(),family_size=3)
        out=ROOT/'results/tables'/run.id;out.mkdir(parents=True)
        annual_path=out/'annual_metrics.csv';trend_path=out/'trend_national_city.csv'
        for path,frame in ((annual_path,combined),(trend_path,trend)):
            temporary=Path(str(path)+'.partial');frame.to_csv(temporary,index=False,encoding='utf-8',na_rep='')
            if len(pd.read_csv(temporary))!=len(frame):raise ValueError('Trend table readback failed')
            temporary.replace(path);run.output(path)
        report=ROOT/'results/reports'/f'{run.id}.json'
        write_json(report,dict(stage='annual_trends',source_years=source_records,support=str(support_path),support_sha256=digest(support_path),
                               evaluation_acceptance=str(evaluation_acceptance_path),evaluation_acceptance_sha256=digest(evaluation_acceptance_path),
                               trend_config=str(options_path),trend_config_sha256=digest(options_path),
                               annual_table=str(annual_path),annual_table_sha256=digest(annual_path),
                               trend_table=str(trend_path),trend_table_sha256=digest(trend_path),
                               primary_family=options['primary_metrics'],primary_family_size=3,
                               interval_scope='pointwise',status='calculated_pending_independent_acceptance'))
        run.output(report);run.finish();publish(ROOT/'data/processed/trends_candidate_current.json',report,run)
        print(str(report),flush=True)
    except BaseException as error:
        logging.exception('Trend run failed');run.finish(error);raise

if __name__=='__main__':main()
