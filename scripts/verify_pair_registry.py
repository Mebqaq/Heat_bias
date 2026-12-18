import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import json
from pathlib import Path
import sys
import numpy as np
from netCDF4 import Dataset
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from heat_bias.project import ROOT,Run,read_config,open_pointer,digest,write_json,publish,validate_sources
from heat_bias.pipeline import local_hours


def main():
    cfg=read_config();run=Run('verify_pair_registry',cfg)
    try:
        spatial_path,_=open_pointer(ROOT/'data/interim/spatial/current.json',cfg,run)
        spatial=json.loads(spatial_path.read_text(encoding='utf-8'))
        catalog_path=Path(spatial['catalog'])
        if digest(catalog_path)!=spatial['catalog_sha256']:raise ValueError('Source catalog changed')
        catalog=json.loads(catalog_path.read_text(encoding='utf-8'))
        validate_sources(catalog['raw_sources'])
        with np.load(spatial['arrays']) as data:domain=data['flat_indices']
        essential=['src/heat_bias/project.py','src/heat_bias/sources.py','src/heat_bias/rules.py',
                   'src/heat_bias/pipeline.py','scripts/study.py']
        expected_code=None;panels=[]
        for year in range(cfg['start_year'],cfg['end_year']+1):
            description,pointer=open_pointer(ROOT/'data/interim/pairs'/f'{year}.json',cfg,run)
            record=json.loads(description.read_text(encoding='utf-8'))
            manifest=json.loads(Path(pointer['manifest']).read_text(encoding='utf-8'))
            code={x['path']:x['sha256'] for x in manifest['code'] if x['path'] in essential}
            if set(code)!=set(essential):raise ValueError(f'Incomplete source snapshot: {year}')
            if expected_code is None:expected_code=code
            if code!=expected_code:raise ValueError(f'Scientific source code differs from first year: {year}')
            data_path=Path(record['data'])
            if record['year']!=year or record['spatial_sha256']!=digest(spatial_path) or digest(data_path)!=record['data_sha256']:
                raise ValueError(f'Annual panel identity, support or hash mismatch: {year}')
            begin=np.datetime64(f'{year}-01-01','h');end=np.datetime64(f'{year+1}-01-01','h')
            times=local_hours(begin,end)
            with Dataset(data_path) as ds:
                ds.set_auto_mask(False)
                expected_utc=(times-np.timedelta64(cfg['utc_offset_hours'],'h')).astype('datetime64[h]').astype(np.int64)
                if not np.array_equal(ds['utc_hours'][:],expected_utc) or not np.array_equal(ds['flat_index'][:],domain):
                    raise ValueError(f'Panel time or grid mismatch: {year}')
                present=np.asarray(ds['source_hour_present'][:])
                should_be=np.ones(len(times),dtype=np.int8)
                if year==cfg['start_year']:should_be[:cfg['utc_offset_hours']]=0
                if not np.array_equal(present,should_be):raise ValueError(f'Source-hour coverage mismatch: {year}')
                valid=np.asarray(ds['valid_hours'][:])
                if valid.shape!=(len(domain),) or np.any(valid<0) or np.any(valid>present.sum()):
                    raise ValueError(f'Invalid valid-hour counts: {year}')
            panels.append(dict(year=year,run_id=pointer['run_id'],description=str(description),description_sha256=digest(description),
                               data=str(data_path),data_sha256=record['data_sha256'],calendar_hours=len(times),
                               source_hours=int(present.sum()),valid_min=int(valid.min()),valid_max=int(valid.max())))
            run.guard.check()
        output=ROOT/'data/processed'/run.id/'pair_registry.json';output.parent.mkdir(parents=True)
        write_json(output,dict(status='accepted_annual_panels_only',spatial=str(spatial_path),spatial_sha256=digest(spatial_path),
                               panels=panels,essential_scientific_code_sha256=expected_code,
                               note='Annual panels verified; fixed common spatial support and trends not yet established.'))
        run.output(output);run.finish();publish(ROOT/'data/processed/pair_registry_current.json',output,run)
        print(str(output),flush=True)
    except BaseException as error:
        run.finish(error);raise

if __name__=='__main__':main()
