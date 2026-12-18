import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from netCDF4 import Dataset
import heat_bias.project as project
import heat_bias.pipeline as pipeline
from heat_bias.project import ROOT, Run, digest, write_json, read_config, publish


class PipelineContract(unittest.TestCase):
    def test_fixed_support_nine_combinations_and_time_groups(self):
        workspace = tempfile.TemporaryDirectory(prefix='heat_pipeline_test_')
        self.addCleanup(workspace.cleanup)
        root = Path(workspace.name)
        cfg=read_config()
        cfg.update(start_year=2006,end_year=2007)
        config_path=root/'synthetic_config.json'
        write_json(config_path,dict(kind='synthetic_test_only',start_year=2006,end_year=2007))
        cfg['_config_path']=str(config_path);cfg['_sha256']=digest(config_path)
        with patch.object(project,'ROOT',root),patch.object(pipeline,'ROOT',root):
            quality=root/'config/source_qc.toml';quality.parent.mkdir(parents=True)
            quality.write_text('schema_version=1\nstudy_id="heat_identification_v3"\nexcluded_utc_days=["2007-07-01"]\n',encoding='utf-8')
            def fixture_pointer(relative,artifact):
                run=Run('synthetic_fixture',cfg);run.output(artifact);run.finish()
                publish(root/relative,artifact,run)
            source=root/'source';source.mkdir()
            catalog=source/'catalog.json';write_json(catalog,dict(kind='synthetic'))
            arrays=source/'weights.npz'
            np.savez(arrays,flat_indices=np.arange(3),area_m2=[1.,2.,3.],administrative_area_m2=6.)
            overlap=source/'overlap.csv';pd.DataFrame(dict(city_code=['000001']*3+['000002'],cell=[0,1,2,0],area_m2=[1.,2.,3.,1.])).to_csv(overlap,index=False)
            coverage=source/'coverage.csv';pd.DataFrame([dict(city_code='000001',city_name='synthetic1',province='synthetic',administrative_area_m2=6.,grid_covered_area_m2=6.),dict(city_code='000002',city_name='synthetic2',province='synthetic',administrative_area_m2=1.,grid_covered_area_m2=1.)]).to_csv(coverage,index=False)
            spatial=source/'spatial.json'
            meta={key:str(value) for key,value in [('catalog',catalog),('arrays',arrays),('overlap',overlap),('coverage',coverage)]}
            meta.update({key+'_sha256':digest(Path(value)) for key,value in list(meta.items())});meta['boundary_files']=[]
            write_json(spatial,meta);fixture_pointer('data/interim/spatial/current.json',spatial)
            expected_t=expected_u=None
            for year in (2006,2007):
                count=len(pipeline.local_hours(f'{year}-01-01',f'{year+1}-01-01'))
                utc=(pipeline.local_hours(f'{year}-01-01',f'{year+1}-01-01')-np.timedelta64(8,'h')).astype('datetime64[h]').astype(np.int64)
                t=np.tile((np.arange(count)%40+5)[:,None],(1,3)).astype(np.float32)
                u=t+np.array([2.,5.,-2.],dtype=np.float32)
                if year==2006:t[:8]=np.nan;u[:8]=np.nan
                if year==2007:
                    t[:200,2]=np.nan;u[:200,2]=np.nan;t[:,0]+=15
                    expected_t,expected_u=t.copy(),u.copy()
                    excluded=(utc.astype('datetime64[h]').astype('datetime64[D]')==np.datetime64('2007-07-01','D'))
                    expected_u[excluded,:]=np.nan
                path=source/f'{year}.nc'
                with Dataset(path,'w') as ds:
                    ds.createDimension('time',count);ds.createDimension('cell',3)
                    ds.createVariable('temperature_c','f4',('time','cell'))[:]=t
                    ds.createVariable('utci_c','f4',('time','cell'))[:]=u
                    ds.createVariable('valid_hours','i4',('cell',))[:]=(np.isfinite(t)&np.isfinite(u)).sum(axis=0)
                    ds.createVariable('flat_index','i4',('cell',))[:]=np.arange(3)
                    ds.createVariable('utc_hours','i8',('time',))[:]=utc
                desc=source/f'{year}.json'
                write_json(desc,dict(year=year,data=str(path),data_sha256=digest(path),spatial=str(spatial),spatial_sha256=digest(spatial),calendar_hours=count))
                fixture_pointer(f'data/interim/pairs/{year}.json',desc)
            for command in ('support','evaluate'):
                run=Run('synthetic_'+command,cfg)
                artifact,pointer=getattr(pipeline,command)(cfg,run,year=2007 if command=='evaluate' else None)
                run.finish();publish(pointer,artifact,run)
            support=json.loads(Path(json.loads((root/'data/processed/support_current.json').read_text())['artifact']).read_text())
            self.assertEqual(support['selected_cells'],2)
            self.assertEqual(support['eligible_cities'],1)
            result=json.loads(artifact.read_text())
            table=pd.read_csv(result['table'])
            self.assertEqual(len(table),9*37*2)
            row=table.loc[(table['geography']=='national')&(table['period_type']=='annual')&
                          (table['utci_target_c']==35)&(table['temperature_threshold_c']==35)].iloc[0]
            percell=[]
            for cell in (0,1):
                t,u=expected_t[:,cell],expected_u[:,cell]
                keep=np.isfinite(t)&np.isfinite(u)
                h=np.count_nonzero(keep&(t>=35)&(u>=35))
                l=np.count_nonzero(keep&(t<35)&(u>=35))
                f=np.count_nonzero(keep&(t>=35)&(u<35))
                c=np.count_nonzero(keep&(t<35)&(u<35))
                percell.append((h,l,f,c))
            weights=[1,2]
            d=sum(w*(l+f)/(h+l+f+c) for w,(h,l,f,c) in zip(weights,percell))/sum(weights)
            union=sum(w*(h+l+f)/(h+l+f+c) for w,(h,l,f,c) in zip(weights,percell))/sum(weights)
            self.assertAlmostEqual(row['disagreement_all_hours'],d)
            self.assertAlmostEqual(row['disagreement_union'],d/union)
            with np.load(result['counts']) as data:
                counts=data['counts_HLFC']
                self.assertEqual(counts.shape,(3,3,37,2,4))
                np.testing.assert_array_equal(counts[:,:,1:13].sum(axis=2),counts[:,:,0])
                np.testing.assert_array_equal(counts[:,:,13:].sum(axis=2),counts[:,:,0])
            write_json(root/'fixture_result.json',dict(kind='synthetic_only',passed=True,scientific_result=False))

    def test_calendar_and_raw_archive_guard(self):
        self.assertEqual(len(pipeline.local_hours('2008-01-01','2009-01-01')),8784)
        self.assertEqual(len(pipeline.local_hours('2007-01-01','2008-01-01')),8760)
        with self.assertRaises(ValueError):project.resolve_source(str(ROOT/'archive_example/current.json'))

if __name__=='__main__':unittest.main()
