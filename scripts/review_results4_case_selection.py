import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from heat_bias.project import ROOT,Run,read_config,digest,open_pointer,write_json,publish


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def main():
    cfg=read_config();run=Run('results4_case_selection_review',cfg)
    folder=ROOT/'results/results4/case_review'/run.id;folder.mkdir(parents=True)
    try:
        summary_path,_=open_pointer(ROOT/'results/results4/composition_current.json',cfg,run)
        summary=read(summary_path)
        producer=read(ROOT/'runs'/summary['run_id']/'manifest.json')
        known={r['path']:r['sha256'] for r in producer['outputs']}
        frames={}
        for key in ['features','air_interval_features','air_conditioned_composition']:
            path=Path(summary[key]);run.input(path);assert digest(path)==known[str(path)]
            frames[key]=pd.read_csv(path,dtype={'code':str})
        features=frames['air_interval_features']
        all_city=features[(features.code!='ALL')&(features.state=='missed')&(features.air_lower_c==30)&(features.air_upper_c==32)].copy()
        assert len(all_city)==352 and (all_city.environment_hours_area_mean>0).all()
        features=all_city.set_index('code')
        joint=frames['air_conditioned_composition']
        joint=joint[(joint.code!='ALL')&(joint.state=='missed')&(joint.air_lower_c==30)&(joint.air_upper_c==32)].copy()
        np.testing.assert_allclose(joint.groupby('code').fraction_within_state_and_air_interval.sum().reindex(features.index),1,atol=3e-12)
        checks={
            'vapour_atleast30_hpa_fraction':joint.vapour_lower_hpa>=30,
            'radiant_difference_atleast20_c_fraction':joint.radiant_lower_c>=20,
            'vapour_atleast30_and_radiant_below20_fraction':(joint.vapour_lower_hpa>=30)&(joint.radiant_upper_c<=20),
            'vapour_below20_and_radiant_atleast20_fraction':(joint.vapour_upper_hpa<=20)&(joint.radiant_lower_c>=20),
        }
        for field,mask in checks.items():
            independent=joint[mask].groupby('code').fraction_within_state_and_air_interval.sum().reindex(features.index,fill_value=0)
            np.testing.assert_allclose(independent,features[field],atol=3e-12)
        ranked_fields=['vapour_atleast30_hpa_fraction','wind_below2_m_s_fraction',
            'radiant_difference_atleast20_c_fraction','vapour_atleast30_and_radiant_below20_fraction',
            'vapour_below20_and_radiant_atleast20_fraction']
        candidates=[]
        for field in ranked_fields:
            features[field+'_rank_desc']=features[field].rank(ascending=False,method='min').astype(int)
            top=features.sort_values([field,'environment_hours_area_mean'],ascending=[False,False]).head(15).reset_index()
            top['selection_axis']=field
            candidates.append(top)
        feature_path=folder/'all_city_compositions_and_ranks.csv'
        features.reset_index().to_csv(feature_path,index=False)
        pd.concat(candidates,ignore_index=True).to_csv(folder/'candidate_comparisons.csv',index=False)
        modal=joint.sort_values(['code','fraction_within_state_and_air_interval'],ascending=[True,False]).groupby('code').head(1)
        modal.to_csv(folder/'city_modal_vapour_radiation_intervals.csv',index=False)
        result=dict(status='computed_city_case_review',run_id=run.id,city_units=352,
            source=str(summary_path),source_sha256=digest(summary_path),
            conditioning='Original 35/35 missed hours at 30<=Ta<32; full city results, no case exclusion',
            ranks=str(feature_path),candidates=str(folder/'candidate_comparisons.csv'),
            modal_intervals=str(folder/'city_modal_vapour_radiation_intervals.csv'),
            selection_axes=ranked_fields,independent_joint_marginal_checks=4*352,
            scope='Reassess examples; do not alter Figure4, original labels, or Results3.')
        write_json(folder/'summary.json',result)
        for path in folder.iterdir():run.output(path)
        run.guard.check();run.finish()
        publish(ROOT/'results/results4/case_review/current.json',folder/'summary.json',run,status='computed_case_review')
        columns=['name','environment_hours_area_mean','vapour_atleast30_hpa_fraction','wind_below2_m_s_fraction',
                 'radiant_difference_atleast20_c_fraction','vapour_atleast30_and_radiant_below20_fraction',
                 'vapour_below20_and_radiant_atleast20_fraction']
        for field in ranked_fields:
            print(field,flush=True)
            print(features.sort_values([field,'environment_hours_area_mean'],ascending=[False,False])[columns].head(8).to_json(orient='records',force_ascii=False),flush=True)
        print('EXISTING_CASES',flush=True)
        print(features.loc[['440400','330700','650400'],columns+[f+'_rank_desc' for f in ranked_fields]].to_json(orient='index',force_ascii=False),flush=True)
        print(json.dumps(dict(folder=str(folder),status='completed'),ensure_ascii=False))
    except BaseException as error:
        if run.record['status']=='running':run.finish(error)
        raise


if __name__=='__main__':main()
