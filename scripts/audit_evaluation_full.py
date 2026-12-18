import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
import json
from pathlib import Path
import sys
import tomllib

import numpy as np
import pandas as pd
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from heat_bias.project import ROOT, Run, digest, open_pointer, read_config, write_json


def direct_period_counts(mask, month, hour):

    rows = [mask.sum(axis=0, dtype=np.int32)]
    rows += [mask[month == m].sum(axis=0, dtype=np.int32) for m in range(1, 13)]
    rows += [mask[hour == h].sum(axis=0, dtype=np.int32) for h in range(24)]
    return np.stack(rows, axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--year', type=int, required=True)
    year = parser.parse_args().year
    cfg = read_config()
    run = Run(f'independent_full_grid_evaluation_audit_{year}', cfg)
    try:
        support_path, _ = open_pointer(ROOT / 'data/processed/support_current.json', cfg, run)
        support_audit, _ = open_pointer(ROOT / 'data/processed/support_acceptance_current.json', cfg, run)
        if json.loads(support_audit.read_text(encoding='utf-8'))['support_sha256'] != digest(support_path):
            raise AssertionError('Support audit mismatch')
        evaluation_path, _ = open_pointer(ROOT / 'data/processed' / f'evaluation_{year}.json', cfg, run)
        support = json.loads(support_path.read_text(encoding='utf-8'))
        evaluation = json.loads(evaluation_path.read_text(encoding='utf-8'))
        if evaluation['year'] != year or evaluation['support_sha256'] != digest(support_path):
            raise AssertionError('Evaluation identity mismatch')
        for key in ('counts', 'table'):
            if digest(Path(evaluation[key])) != evaluation[key + '_sha256']:
                raise AssertionError('Evaluation output changed')
        entry = next(e for e in support['panels'] if e['year'] == year)
        if digest(Path(entry['description'])) != entry['sha256']:
            raise AssertionError('Panel description changed')
        panel = json.loads(Path(entry['description']).read_text(encoding='utf-8'))
        with np.load(support['arrays']) as ds:
            selected = ds['selected'].copy()
        with np.load(evaluation['counts']) as ds:
            counts = ds['counts_HLFC']
            valid = ds['valid_hours']
            if not np.array_equal(ds['cell_indices'], np.flatnonzero(selected)):
                raise AssertionError('Evaluation grid order mismatch')
        times = pd.date_range(f'{year}-01-01', f'{year + 1}-01-01', freq='h', inclusive='left')
        month, hour = times.month.to_numpy(), times.hour.to_numpy()
        if digest(Path(support['source_qc'])) != support['source_qc_sha256']:
            raise AssertionError('Source quality policy changed')
        policy = tomllib.loads(Path(support['source_qc']).read_text(encoding='utf-8'))
        processed = 0
        with Dataset(panel['data']) as ds:
            ds.set_auto_mask(False)
            utc_days=np.asarray(ds['utc_hours'][:],dtype=np.int64).astype('datetime64[h]').astype('datetime64[D]')
            accepted=~np.isin(utc_days,np.asarray(policy['excluded_utc_days'],dtype='datetime64[D]'))
            chunk = ds['temperature_c'].chunking()[1]
            for start in range(0, len(selected), chunk):
                stop = min(start + chunk, len(selected))
                local = np.flatnonzero(selected[start:stop])
                if not len(local):
                    continue
                t = np.asarray(ds['temperature_c'][:, start:stop])[:, local]
                u = np.asarray(ds['utci_c'][:, start:stop])[:, local]
                joint = np.isfinite(t) & np.isfinite(u) & accepted[:,None]
                end = processed + len(local)
                if not np.array_equal(direct_period_counts(joint, month, hour), valid[:, processed:end]):
                    raise AssertionError('Full-grid valid counts mismatch')
                for k, target in enumerate(cfg['utci_targets_c']):
                    heat = u >= target
                    for r, threshold in enumerate(cfg['temperature_thresholds_c']):
                        hot = t >= threshold
                        for state, mask in enumerate((joint & hot & heat, joint & ~hot & heat,
                                                      joint & hot & ~heat, joint & ~hot & ~heat)):
                            if not np.array_equal(direct_period_counts(mask, month, hour), counts[k, r, :, processed:end, state]):
                                raise AssertionError(f'Full-grid direct counts mismatch at {start}/{k}/{r}/{state}')
                processed = end
                if start % 1024 == 0:
                    print(f'Full-grid independently checked {processed}/{int(selected.sum())} cells', flush=True)
                run.guard.check()
        if processed != int(selected.sum()):
            raise AssertionError('Incomplete direct grid audit')
        output = ROOT / 'results/reports' / (run.id + '.json')
        write_json(output, dict(status='passed', year=year, evaluation=str(evaluation_path),
                                evaluation_sha256=digest(evaluation_path), support=str(support_path),
                                support_sha256=digest(support_path), grid_cells=processed,
                                periods=37, threshold_combinations=9, classes=4,
                                scope='All fixed-support cells, hourly observations and periods; independent direct Boolean states.'))
        run.output(output)
        run.finish()
        print(str(output), flush=True)
    except BaseException as error:
        run.finish(error)
        raise


if __name__ == '__main__':
    main()
