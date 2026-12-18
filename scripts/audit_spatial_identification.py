import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from heat_bias.project import ROOT, Run, digest, read_config, write_json, publish, load_generated


LOCATIONS = [('Beijing', 39.9, 116.4), ('Shanghai', 31.2, 121.5), ('Guangzhou', 23.1, 113.3),
             ('Urumqi', 43.8, 87.6), ('Lhasa', 29.65, 91.1), ('Chengdu', 30.7, 104.1),
             ('Harbin', 45.8, 126.6), ('Wuhan', 30.6, 114.3)]


def main():
    cfg = read_config()
    run = Run('independent_spatial_identification_audit', cfg)
    try:
        REPORT = load_generated('results/results1/spatial_current.json', cfg, run)
        candidate = json.loads(REPORT.read_text(encoding='utf-8'))
        run.input(REPORT)
        for key in ('grid_table', 'city_table', 'trend_report', 'support'):
            if digest(Path(candidate[key])) != candidate[key + '_sha256']:
                raise ValueError('Spatial input checksum changed: ' + key)
        grid = pd.read_csv(candidate['grid_table'])
        primary = grid[(grid.utci_target_c == 35) & (grid.temperature_threshold_c == 35)]
        chosen = []
        for name, lat, lon in LOCATIONS:
            distance = (primary.latitude - lat)**2 + (primary.longitude - lon)**2
            row = primary.loc[distance.idxmin()]
            chosen.append(dict(name=name, lat=lat, lon=lon, cell=int(row.domain_cell), distance_degrees=float(np.sqrt(distance.min()))))
        if len({v['cell'] for v in chosen}) != len(chosen):
            raise AssertionError('Preselected locations unexpectedly map to the same cell')
        cells = [v['cell'] for v in chosen]
        series = {(target, threshold, cell): [] for target in cfg['utci_targets_c']
                  for threshold in cfg['temperature_thresholds_c'] for cell in cells}
        years = []
        for item in candidate['source_years']:
            if digest(Path(item['counts'])) != item['counts_sha256']:
                raise ValueError('Raw grid count artifact changed')
            with np.load(item['counts']) as f:
                local = f['cell_indices']
                indices = [int(np.flatnonzero(local == cell)[0]) for cell in cells]
                data = f['counts_HLFC'][:, :, 0, indices, :]
                valid = f['valid_hours'][0, indices]
            years.append(item['year'])
            for i, target in enumerate(cfg['utci_targets_c']):
                for j, threshold in enumerate(cfg['temperature_thresholds_c']):
                    for k, cell in enumerate(cells):
                        h, l, false, c = (int(x) for x in data[i, j, k])
                        n = int(valid[k])
                        if h + l + false + c != n:
                            raise AssertionError('Counts do not sum to the grid denominator')
                        series[(target, threshold, cell)].append((h, l, false, c, n))
            run.guard.check()
        years = np.asarray(years)
        checked = 0
        for (target, threshold, cell), rows in series.items():
            a = np.asarray(rows, dtype=float)
            h, l, f, c, n = a.T
            raw_rates = {'heat_share': (h+l)/n, 'missed_share': l/n, 'false_share': f/n,
                         'disagreement_all_hours': (l+f)/n,
                         'miss_fraction': np.divide(l, h+l, out=np.full(len(years), np.nan), where=(h+l)>0),
                         'false_positive_rate': np.divide(f, f+c, out=np.full(len(years), np.nan), where=(f+c)>0)}
            stored = grid[(grid.utci_target_c == target) & (grid.temperature_threshold_c == threshold)
                          & (grid.domain_cell == cell)].iloc[0]
            for name, val in [('valid_hours', n.sum()), ('hit_hours', h.sum()), ('missed_hours', l.sum()),
                              ('false_hours', f.sum()), ('correct_hours', c.sum()), ('target_hours', (h+l).sum())]:
                if int(stored[name]) != int(val):
                    raise AssertionError('Stored pooled count differs: ' + name)
            for name, arr in raw_rates.items():
                good = np.isfinite(arr)
                if int(stored['defined_years_' + name]) != int(good.sum()):
                    raise AssertionError('Number of defined years differs')
                if good.any() and not np.isclose(stored['annual_mean_' + name], np.mean(arr[good]), atol=1e-12):
                    raise AssertionError('Annual grid mean differs')
                slope_key = 'trend_' + name + '_pp_per_decade'
                if good.all():
                    slope = np.polyfit(years - np.mean(years), arr, 1)[0] * 1000
                    if not np.isclose(stored[slope_key], slope, rtol=1e-9, atol=1e-10):
                        raise AssertionError('OLS grid slope differs')
                elif not pd.isna(stored[slope_key]):
                    raise AssertionError('Incomplete event series should have a missing trend')
            if (h+l).sum() > 0 and not np.isclose(stored.pooled_miss_fraction, l.sum()/(h+l).sum(), atol=1e-12):
                raise AssertionError('Pooled miss fraction differs')
            checked += 1
        trend = json.loads(Path(candidate['trend_report']).read_text(encoding='utf-8'))
        if digest(Path(trend['annual_table'])) != trend['annual_table_sha256']:
            raise ValueError('City annual table changed')
        annual = pd.read_csv(trend['annual_table'], dtype={'code': str})
        annual = annual[annual.geography == 'city']
        cities = pd.read_csv(candidate['city_table'], dtype={'code': str})
        keys = ['code', 'utci_target_c', 'temperature_threshold_c']
        metrics = ['heat_share', 'missed_share', 'false_share', 'disagreement_all_hours', 'miss_fraction', 'false_positive_rate']
        independent = annual.groupby(keys)[metrics].agg(['mean', 'count'])
        for row in cities.itertuples():
            ref = independent.loc[(row.code, row.utci_target_c, row.temperature_threshold_c)]
            for metric in metrics:
                mean, count = ref[(metric, 'mean')], ref[(metric, 'count')]
                saved = getattr(row, 'annual_mean_' + metric)
                if int(count) != int(getattr(row, 'defined_years_' + metric)):
                    raise AssertionError('City-year valid count differs')
                if not ((pd.isna(mean) and pd.isna(saved)) or np.isclose(mean, saved, rtol=1e-11, atol=1e-11)):
                    raise AssertionError('City mean differs')
        output = ROOT / 'results/reports' / (run.id + '.json')
        write_json(output, dict(status='passed_selected_grid_series_and_all_city_means', candidate=str(REPORT),
                                candidate_sha256=digest(REPORT), locations=chosen,
                                grid_series_checked=checked, city_threshold_rows_checked=len(cities),
                                interpretation='Recomputed selected cell-year ratios and slopes directly from accepted counts; '
                                               'all city means reproduced from accepted annual summaries. This does not validate '
                                               'source measurements, all grid cells, or inferential significance.'))
        run.output(output)
        run.finish()
        publish(ROOT / 'results/results1/spatial_acceptance_current.json', output, run)
        print(str(output), flush=True)
    except BaseException as error:
        run.finish(error)
        raise


if __name__ == '__main__':
    main()
