import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import argparse
import json
import math
from pathlib import Path
import sys
import tomllib

import numpy as np
import pandas as pd
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from heat_bias.project import ROOT, Run, digest, open_pointer, read_config, write_json


def check_year(year, cfg, run, support_path, support, space, spatial):
    description, _ = open_pointer(ROOT / 'data/processed' / f'evaluation_{year}.json', cfg, run)
    meta = json.loads(description.read_text(encoding='utf-8'))
    if meta['year'] != year or meta['support_sha256'] != digest(support_path):
        raise AssertionError('Evaluation year or fixed support mismatch')
    for key in ('counts', 'table'):
        if digest(Path(meta[key])) != meta[key + '_sha256']:
            raise AssertionError('Evaluation output checksum mismatch: ' + key)
    panel_entry = next(e for e in support['panels'] if e['year'] == year)
    panel_path = Path(panel_entry['description'])
    if digest(panel_path) != panel_entry['sha256']:
        raise AssertionError('Annual panel description changed')
    panel = json.loads(panel_path.read_text(encoding='utf-8'))
    with np.load(meta['counts']) as archive:
        counts = archive['counts_HLFC']
        valid = archive['valid_hours']
        indices = archive['cell_indices']
    expected_indices = np.flatnonzero(space['selected'])
    if not np.array_equal(indices, expected_indices):
        raise AssertionError('Evaluation grid differs from fixed support')
    if counts.shape != (3, 3, 37, len(indices), 4) or valid.shape != (37, len(indices)):
        raise AssertionError('Unexpected count dimensions')
    if (np.any(counts < 0) or not np.array_equal(counts.sum(axis=-1), np.broadcast_to(valid, counts.shape[:-1]))
            or not np.array_equal(counts[:, :, 1:13].sum(axis=2), counts[:, :, 0])
            or not np.array_equal(counts[:, :, 13:37].sum(axis=2), counts[:, :, 0])):
        raise AssertionError('Class, month or hour counts fail conservation')
    if not np.array_equal(valid[1:13].sum(axis=0), valid[0]) or not np.array_equal(valid[13:37].sum(axis=0), valid[0]):
        raise AssertionError('Valid month or hour counts fail conservation')

    for i in (1, 2):
        if not np.array_equal(counts[:, 0, ..., 0] + counts[:, 0, ..., 1],
                              counts[:, i, ..., 0] + counts[:, i, ..., 1]):
            raise AssertionError('UTCI event count depends on the air threshold')
        if not np.array_equal(counts[0, :, ..., 0] + counts[0, :, ..., 2],
                              counts[i, :, ..., 0] + counts[i, :, ..., 2]):
            raise AssertionError('Air event count depends on the UTCI threshold')
    da, du = np.diff(counts, axis=1), np.diff(counts, axis=0)
    if (np.any(da[..., 0] > 0) or np.any(da[..., 1] < 0) or np.any(da[..., 2] > 0) or np.any(da[..., 3] < 0)
            or np.any(du[..., 0] > 0) or np.any(du[..., 1] > 0) or np.any(du[..., 2] < 0) or np.any(du[..., 3] < 0)):
        raise AssertionError('Threshold nesting identities failed')
    del da, du

    sample = np.unique(np.linspace(0, len(indices) - 1, 8, dtype=int))
    times = pd.date_range(f'{year}-01-01', f'{year + 1}-01-01', freq='h', inclusive='left')
    with Dataset(panel['data']) as ds:
        ds.set_auto_mask(False)
        t = np.asarray(ds['temperature_c'][:, indices[sample]])
        u = np.asarray(ds['utci_c'][:, indices[sample]])
        dates = np.asarray(ds['utc_hours'][:],dtype=np.int64).astype('datetime64[h]').astype('datetime64[D]')
    if digest(Path(support['source_qc'])) != support['source_qc_sha256']:
        raise AssertionError('Source quality policy changed')
    policy = tomllib.loads(Path(support['source_qc']).read_text(encoding='utf-8'))
    accepted = ~np.isin(dates,np.asarray(policy['excluded_utc_days'],dtype='datetime64[D]'))
    paired = np.isfinite(t) & np.isfinite(u)
    paired &= accepted[:,None]
    period_masks = [np.ones(len(times), bool)] + [times.month == x for x in range(1, 13)] + [times.hour == x for x in range(24)]
    for k, target in enumerate(cfg['utci_targets_c']):
        for r, threshold in enumerate(cfg['temperature_thresholds_c']):
            a, b = t >= threshold, u >= target
            states = (paired & a & b, paired & ~a & b, paired & a & ~b, paired & ~a & ~b)
            for p, period in enumerate(period_masks):
                for s, mask in enumerate(states):
                    direct = mask[period].sum(axis=0)
                    if not np.array_equal(direct, counts[k, r, p, sample, s]):
                        raise AssertionError(f'Direct classification mismatch {year}/{k}/{r}/{p}/{s}')

    city = pd.read_csv(support['cities'], dtype={'city_code': str})
    overlap = pd.read_csv(spatial['overlap'], dtype={'city_code': str})
    codes = sorted(city.loc[city['eligible'], 'city_code'].tolist())
    chosen_codes = [codes[i] for i in np.unique(np.linspace(0, len(codes) - 1, 3, dtype=int))]
    mapping = np.full(len(space['selected']), -1, int)
    mapping[indices] = np.arange(len(indices))
    groups = [('ALL', np.asarray(space['area_m2'][indices], float))]
    for code in chosen_codes:
        pieces = overlap.loc[(overlap['city_code'] == code) & space['selected'][overlap['cell'].to_numpy()]]
        weights = np.zeros(len(indices), float)
        weights[mapping[pieces['cell'].to_numpy()]] = pieces['area_m2'].to_numpy()
        groups.append((code, weights))
    table = pd.read_csv(meta['table'], dtype={'code': str})
    sample_periods = [(0, 'annual', 0), (1, 'month', 1), (7, 'month', 7), (27, 'hour_beijing', 14)]
    assertions = 0
    for code, weights in groups:
        use = weights > 0
        if not use.any():
            raise AssertionError('No area for chosen group')
        weights = weights[use] / weights[use].sum()
        for p, period_type, period_value in sample_periods:
            rows = table[(table['code'] == code) & (table['period_type'] == period_type) & (table['period_value'] == period_value)]
            if len(rows) != 9:
                raise AssertionError('Unexpected table row count')
            for k, target in enumerate(cfg['utci_targets_c']):
                for r, threshold in enumerate(cfg['temperature_thresholds_c']):
                    row = rows[(rows['utci_target_c'] == target) & (rows['temperature_threshold_c'] == threshold)]
                    if len(row) != 1:
                        raise AssertionError('Threshold row missing or duplicated')
                    row = row.iloc[0]
                    grid_rates = counts[k, r, p, use, :] / valid[p, use, None]
                    h, l, f, c = np.sum(grid_rates * weights[:, None], axis=0)
                    values = {'heat_share': h + l, 'identified_share': h + f, 'hit_share': h,
                              'correct_rejection_share': c, 'missed_share': l, 'false_share': f,
                              'miss_fraction': l / (h + l) if h + l else np.nan,
                              'false_positive_rate': f / (f + c) if f + c else np.nan,
                              'disagreement_all_hours': l + f,
                              'disagreement_union': (l + f) / (h + l + f) if h + l + f else np.nan,
                              'precision': h / (h + f) if h + f else np.nan,
                              'net_share_difference': l - f}
                    for key, value in values.items():
                        observed = float(row[key])
                        if not (math.isnan(value) and math.isnan(observed)) and not math.isclose(value, observed, abs_tol=1e-12):
                            raise AssertionError(f'Area metric mismatch: {year}/{code}/{key}')
                        assertions += 1
    run.guard.check()
    return dict(year=year, output=str(description), output_sha256=digest(description),
                sampled_grid_cells=len(sample), direct_periods=37, threshold_combinations=9,
                summary_geographies=[x[0] for x in groups], summary_periods=4,
                independently_checked_metric_values=assertions)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--year', type=int, action='append', required=True)
    args = parser.parse_args()
    cfg = read_config()
    if len(args.year) != len(set(args.year)) or any(y < cfg['start_year'] or y > cfg['end_year'] for y in args.year):
        raise ValueError('Years must be unique and within the configured period')
    run = Run('independent_evaluation_audit', cfg)
    try:
        support_path, _ = open_pointer(ROOT / 'data/processed/support_current.json', cfg, run)
        accepted_path, _ = open_pointer(ROOT / 'data/processed/support_acceptance_current.json', cfg, run)
        accepted = json.loads(accepted_path.read_text(encoding='utf-8'))
        support = json.loads(support_path.read_text(encoding='utf-8'))
        if accepted['support_sha256'] != digest(support_path) or not accepted['passed']:
            raise AssertionError('Fixed support has not passed the independent audit')
        spatial = json.loads(Path(support['spatial']).read_text(encoding='utf-8'))
        with np.load(support['arrays']) as ds:
            space = {key: ds[key] for key in ds.files}
        checks = []
        for year in sorted(args.year):
            checks.append(check_year(year, cfg, run, support_path, support, space, spatial))
            print(f'independent evaluation audit passed: {year}', flush=True)
        report = ROOT / 'results/reports' / (run.id + '.json')
        write_json(report, dict(status='passed', support=str(support_path), support_sha256=digest(support_path),
                                fixed_support_audit=str(accepted_path), checks=checks,
                                note='Sampled independent boolean and weighted-summary checks, plus full-grid count identities.'))
        run.output(report)
        run.finish()
        print(str(report), flush=True)
    except BaseException as error:
        run.finish(error)
        raise


if __name__ == '__main__':
    main()
