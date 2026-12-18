import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from heat_bias.project import ROOT, Run, digest, open_pointer, read_config, write_json, publish
from heat_bias.spatial_summary import GridSummary


def main():
    cfg = read_config()
    run = Run('spatial_identification_summary', cfg)
    try:
        support_path, _ = open_pointer(ROOT / 'data/processed/support_current.json', cfg, run)
        spatial_path, _ = open_pointer(ROOT / 'data/interim/spatial/current.json', cfg, run)
        accept_path, _ = open_pointer(ROOT / 'data/processed/trends_acceptance_current.json', cfg, run)
        quality_path, _ = open_pointer(ROOT / 'data/processed/source_version_acceptance_current.json', cfg, run)
        support = json.loads(support_path.read_text(encoding='utf-8'))
        spatial = json.loads(spatial_path.read_text(encoding='utf-8'))
        accepted = json.loads(accept_path.read_text(encoding='utf-8'))
        quality = json.loads(quality_path.read_text(encoding='utf-8'))
        if (accepted['status'] != 'accepted' or quality['status'] != 'accepted_for_figures'
                or accepted['support_sha256'] != digest(support_path)
                or quality['support_sha256'] != digest(support_path)
                or support['spatial_sha256'] != digest(spatial_path)):
            raise ValueError('Input acceptance and fixed supports disagree')
        for meta, keys in ((support, ('arrays', 'cities')), (spatial, ('arrays',))):
            for key in keys:
                if digest(Path(meta[key])) != meta[key + '_sha256']:
                    raise ValueError('Fixed support input checksum mismatch: ' + key)
        with np.load(support['arrays']) as f:
            selected, area, flat = f['selected'], f['area_m2'], f['flat_indices']
        with np.load(spatial['arrays']) as f:
            lat, lon = f['latitude'], f['longitude']
            if not np.array_equal(flat, f['flat_indices']):
                raise ValueError('Spatial and support grids differ')
        cell_indices = np.flatnonzero(selected)
        weights = area[cell_indices]
        if np.any(weights <= 0):
            raise ValueError('Invalid fixed area weight')
        yy, xx = np.divmod(flat[cell_indices], len(lon))
        trend_report_path = Path(accepted['candidate_report'])
        if digest(trend_report_path) != accepted['candidate_sha256']:
            raise ValueError('Trend report checksum mismatch')
        trends = json.loads(trend_report_path.read_text(encoding='utf-8'))
        if digest(Path(trends['annual_table'])) != trends['annual_table_sha256']:
            raise ValueError('Accepted annual table checksum mismatch')
        years = list(range(cfg['start_year'], cfg['end_year'] + 1))
        targets = cfg['utci_targets_c']
        thresholds = cfg['temperature_thresholds_c']
        shape = (len(targets), len(thresholds), len(cell_indices))
        summary = GridSummary(shape, years)
        source_years = []
        for year in years:
            path, _ = open_pointer(ROOT / 'data/processed' / f'evaluation_{year}.json', cfg, run)
            expected = next(x for x in trends['source_years'] if x['year'] == year)
            if str(path) != expected['evaluation'] or digest(path) != expected['sha256']:
                raise ValueError('Yearly counts are not the accepted trend input')
            meta = json.loads(path.read_text(encoding='utf-8'))
            if (meta['support_sha256'] != digest(support_path) or meta['year'] != year
                    or meta['utci_targets_c'] != targets or meta['temperature_thresholds_c'] != thresholds
                    or meta['periods'][0] != ['annual', 0]):
                raise ValueError('Yearly grid metadata mismatch')
            counts_path = Path(meta['counts'])
            if digest(counts_path) != meta['counts_sha256']:
                raise ValueError('Yearly grid counts checksum mismatch')
            with np.load(counts_path) as f:
                if not np.array_equal(f['cell_indices'], cell_indices):
                    raise ValueError('Yearly grid support differs')
                counts = f['counts_HLFC'][:, :, 0, :, :]
                valid = f['valid_hours'][0, :]
                summary.add(year, counts, valid)
            source_years.append(dict(year=year, evaluation=str(path), sha256=digest(path),
                                     counts=str(counts_path), counts_sha256=meta['counts_sha256']))
            run.guard.check()
            print(f'Fixed-grid summary accumulated for {year}', flush=True)
        result = summary.finish()
        national = pd.read_csv(trends['annual_table'])
        national = national[national['geography'] == 'national']
        for i, target in enumerate(targets):
            for j, threshold in enumerate(thresholds):
                group = national[(national['utci_target_c'] == target) &
                                 (national['temperature_threshold_c'] == threshold)]
                if len(group) != len(years):
                    raise ValueError('National annual series is incomplete')
                for key in ('heat_share', 'missed_share', 'false_share', 'disagreement_all_hours'):
                    from_grids = np.average(result['annual_mean_' + key][i, j, :], weights=weights)
                    if not np.isclose(from_grids, group[key].mean(), rtol=1e-11, atol=1e-11):
                        raise AssertionError('Grid and national area-time summaries disagree')
        repeated = lambda x: np.broadcast_to(np.asarray(x)[None, None, :], shape).ravel()
        columns = dict(utci_target_c=np.broadcast_to(np.asarray(targets)[:, None, None], shape).ravel(),
                       temperature_threshold_c=np.broadcast_to(np.asarray(thresholds)[None, :, None], shape).ravel(),
                       domain_cell=repeated(cell_indices), flat_index=repeated(flat[cell_indices]),
                       latitude=repeated(lat[yy]), longitude=repeated(lon[xx]), fixed_union_area_m2=repeated(weights))
        columns.update({key: value.ravel() for key, value in result.items()})
        grid = pd.DataFrame(columns)
        if len(grid) != len(targets) * len(thresholds) * len(cell_indices) or grid.duplicated(
                ['utci_target_c', 'temperature_threshold_c', 'domain_cell']).any():
            raise AssertionError('Grid table does not contain every threshold combination')
        all_annual = pd.read_csv(trends['annual_table'], dtype={'code': str})
        city = all_annual[all_annual['geography'] == 'city'].copy()
        keys = ['code', 'name', 'utci_target_c', 'temperature_threshold_c']
        metrics = ['heat_share', 'missed_share', 'false_share', 'disagreement_all_hours', 'miss_fraction', 'false_positive_rate']
        if city.duplicated(keys + ['year']).any():
            raise ValueError('Duplicate city-year threshold combination')
        cities = city.groupby(keys, as_index=False, sort=True).agg(
            **{'annual_mean_' + m: (m, 'mean') for m in metrics},
            **{'defined_years_' + m: (m, 'count') for m in metrics})
        eligibility = pd.read_csv(support['cities'], dtype={'city_code': str})
        eligible = eligibility[eligibility['eligible']].rename(columns={'city_code': 'code'})
        cities = cities.merge(eligible[['code', 'province', 'common_administrative_fraction']],
                              on='code', how='left', validate='many_to_one')
        if cities['province'].isna().any() or len(cities) != len(eligible) * len(targets) * len(thresholds):
            raise AssertionError('City summaries disagree with fixed eligibility')
        if np.any(cities['defined_years_heat_share'] != len(years)):
            raise AssertionError('Incomplete city annual heat-share series')
        out = ROOT / 'results/tables' / run.id
        out.mkdir(parents=True)
        grid_path, city_path = out / 'grid_20year_9_combinations.csv.gz', out / 'cities_20year_9_combinations.csv'
        partial = grid_path.with_name(grid_path.name + '.partial')
        grid.to_csv(partial, index=False, na_rep='', compression='gzip')
        os.replace(partial, grid_path)
        partial = city_path.with_name(city_path.name + '.partial')
        cities.to_csv(partial, index=False, na_rep='', encoding='utf-8')
        os.replace(partial, city_path)
        run.output(grid_path)
        run.output(city_path)
        output = ROOT / 'results/reports' / (run.id + '.json')
        write_json(output, dict(status='exploratory_spatial_tables_pending_independent_audit', years=years,
                                support=str(support_path), support_sha256=digest(support_path),
                                fixed_cells=len(cell_indices), eligible_cities=len(eligible),
                                source_years=source_years, trend_report=str(trend_report_path),
                                trend_report_sha256=digest(trend_report_path),
                                grid_table=str(grid_path), grid_table_sha256=digest(grid_path),
                                city_table=str(city_path), city_table_sha256=digest(city_path),
                                interpretation='Annual means are arithmetic averages of per-year rates; '
                                               'pooled grid conditional ratios use all counts across years. '
                                               'Zero event denominators are missing. Slopes are OLS over all 20 '
                                               'defined annual rates only, with no inference or significance map. '
                                               'Cities describe administrative-area averages, not urban-core microclimate.'))
        run.output(output)
        run.finish()
        publish(ROOT / 'results/results1/spatial_current.json', output, run)
        print(str(output), flush=True)
    except BaseException as error:
        run.finish(error)
        raise


if __name__ == '__main__':
    main()
