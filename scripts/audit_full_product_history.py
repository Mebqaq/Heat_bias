import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import json
from pathlib import Path
import re
import sqlite3
import sys
import zipfile

from netCDF4 import Dataset
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from heat_bias.project import ROOT, Run, digest, open_pointer, read_config, write_json


def main():
    cfg = read_config()
    run = Run('all_thermal_product_history_audit', cfg)
    connections = []
    try:
        catalog_path, _ = open_pointer(ROOT / 'data/catalog/current.json', cfg, run)
        environment_path, _ = open_pointer(ROOT / 'data/catalog/environment_current.json', cfg, run)
        catalog = json.loads(catalog_path.read_text(encoding='utf-8'))
        environment = json.loads(environment_path.read_text(encoding='utf-8'))
        if digest(Path(catalog['database'])) != catalog['database_sha256'] or digest(Path(environment['database'])) != environment['database_sha256']:
            raise AssertionError('Source index changed')
        connections = [sqlite3.connect(Path(catalog['database']).as_uri() + '?mode=ro', uri=True),
                       sqlite3.connect(Path(environment['database']).as_uri() + '?mode=ro', uri=True)]
        output_rows = []
        for year in range(cfg['start_year'], cfg['end_year'] + 1):
            for variable, db in zip(('utci', 'mrt'), connections):
                records = db.execute(f'SELECT day,path,member FROM {variable} WHERE day>=? AND day<? ORDER BY day',
                                     (f'{year}-01-01', f'{year+1}-01-01')).fetchall()
                days = pd.date_range(f'{year}-01-01', f'{year+1}-01-01', freq='D', inclusive='left')
                if [x[0] for x in records] != days.strftime('%Y-%m-%d').tolist():
                    raise AssertionError('Daily inventory gap or duplication')
                archive = None
                archive_path = None
                try:
                    for day, path, member in records:
                        if path != archive_path:
                            if archive:
                                archive.close()
                            archive = zipfile.ZipFile(path)
                            archive_path = path
                        payload = archive.read(member)
                        with Dataset('thermal.nc', memory=payload) as dataset:
                            history = str(getattr(dataset, 'history', ''))


                        internal = sorted(set(re.findall(r'ECMWF_(?:utci|mrt)_\d{8}_(v\d+\.\d+)_(con|int)', history)))
                        external = sorted(set(re.findall(r'ECMWF_(?:utci|mrt)_\d{8}_(v\d+\.\d+)_(con|int)', member)))
                        output_rows.append(dict(day=day, variable=variable, member=member,
                                                external=';'.join(v+'_'+s for v,s in external),
                                                internal=';'.join(v+'_'+s for v,s in internal),
                                                regular_grid_step='-setgridtype,regular' in history))
                        run.guard.check()
                finally:
                    if archive:
                        archive.close()
            print(f'UTCI and MRT source history recorded for {year}', flush=True)
        table_dir = ROOT / 'results/tables' / run.id
        table_dir.mkdir(parents=True)
        table = table_dir / 'thermal_source_history_2006_2025.csv'
        pd.DataFrame(output_rows).to_csv(table, index=False, encoding='utf-8')
        if len(pd.read_csv(table)) != len(output_rows):
            raise AssertionError('History table readback failed')
        report = ROOT / 'results/reports' / (run.id + '.json')
        write_json(report, dict(status='recorded_requires_interpretation', table=str(table), table_sha256=digest(table),
                                rows=len(output_rows), source_catalog=str(catalog_path),
                                environment_catalog=str(environment_path),
                                note='All available day/member histories; version names in histories are not independent proof of correctness.'))
        run.output(table)
        run.output(report)
        run.finish()
        print(str(report), flush=True)
    except BaseException as error:
        run.finish(error)
        raise
    finally:
        for connection in connections:
            connection.close()


if __name__ == '__main__':
    main()
