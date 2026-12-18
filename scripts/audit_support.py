import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import json
import math
from pathlib import Path
import sys
import tomllib

import numpy as np
import pandas as pd
from netCDF4 import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from heat_bias.project import ROOT, Run, digest, open_pointer, publish, read_config, write_json


def main():
    cfg = read_config()
    run = Run('independent_support_audit', cfg)
    try:
        registry_path, _ = open_pointer(ROOT / 'data/processed/pair_registry_current.json', cfg, run)
        support_path, _ = open_pointer(ROOT / 'data/processed/support_current.json', cfg, run)
        registry = json.loads(registry_path.read_text(encoding='utf-8'))
        support = json.loads(support_path.read_text(encoding='utf-8'))
        spatial_path = Path(support['spatial'])
        if digest(spatial_path) != support['spatial_sha256'] or digest(spatial_path) != registry['spatial_sha256']:
            raise AssertionError('Support and annual registry do not share the same spatial inputs')
        spatial = json.loads(spatial_path.read_text(encoding='utf-8'))
        if digest(Path(support['source_qc'])) != support['source_qc_sha256']:
            raise AssertionError('Source quality policy changed')
        policy = tomllib.loads(Path(support['source_qc']).read_text(encoding='utf-8'))
        excluded_days = np.asarray(policy['excluded_utc_days'], dtype='datetime64[D]')
        for meta, keys in ((support, ('arrays', 'cities')), (spatial, ('arrays', 'overlap', 'coverage'))):
            for key in keys:
                if digest(Path(meta[key])) != meta[key + '_sha256']:
                    raise AssertionError('Input changed: ' + key)
        with np.load(spatial['arrays']) as source:
            flat = source['flat_indices'].copy()
            area = source['area_m2'].copy()
            union_area = float(source['administrative_area_m2'])
        with np.load(support['arrays']) as source:
            selected = source['selected'].astype(bool)
            if not np.array_equal(flat, source['flat_indices']) or not np.array_equal(area, source['area_m2']):
                raise AssertionError('Spatial identities or weights changed')
        years = range(cfg['start_year'], cfg['end_year'] + 1)
        if [entry['year'] for entry in registry['panels']] != list(years):
            raise AssertionError('Annual registry is incomplete')
        registered = {item['year']: item for item in registry['panels']}
        if [entry['year'] for entry in support['panels']] != list(years):
            raise AssertionError('Support panel list is incomplete')
        for item in support['panels']:
            original = registered[item['year']]
            if item['description'] != original['description'] or item['sha256'] != original['description_sha256']:
                raise AssertionError('Support was built from a panel other than the accepted registry')
        eligible_by_year = []
        for entry in registry['panels']:
            with Dataset(entry['data']) as ds:
                ds.set_auto_mask(False)
                valid = np.asarray(ds['valid_hours'][:], dtype=np.int64)
                if not np.array_equal(flat, ds['flat_index'][:]):
                    raise AssertionError('Annual grid differs')
                dates=np.asarray(ds['utc_hours'][:],dtype=np.int64).astype('datetime64[h]').astype('datetime64[D]')
                removed=np.flatnonzero(np.isin(dates,excluded_days))
                if len(removed):
                    valid -= (np.isfinite(ds['temperature_c'][removed,:]) & np.isfinite(ds['utci_c'][removed,:])).sum(axis=0)

            eligible_by_year.append(valid * 100 >= 99 * entry['calendar_hours'])
            run.guard.check()
        if cfg['minimum_annual_valid_fraction'] != 0.99:
            raise AssertionError('Independent integer rule only supports the recorded 99% threshold')
        expected = np.logical_and.reduce(eligible_by_year)
        if not np.array_equal(expected, selected):
            raise AssertionError('Fixed grid differs from the independent 20-year intersection')

        overlap = pd.read_csv(spatial['overlap'], dtype={'city_code': str})
        coverage = pd.read_csv(spatial['coverage'], dtype={'city_code': str}).set_index('city_code')
        city = pd.read_csv(support['cities'], dtype={'city_code': str}).set_index('city_code')
        if set(city.index) != set(coverage.index) or city.index.has_duplicates:
            raise AssertionError('City identities differ')
        if overlap.duplicated(['city_code', 'cell']).any():
            raise AssertionError('A city-grid overlap occurs more than once')
        by_city = {}
        for record in overlap.itertuples(index=False):
            if record.cell < 0 or record.cell >= len(flat) or record.area_m2 < 0:
                raise AssertionError('Invalid overlap')
            if expected[record.cell]:
                by_city.setdefault(record.city_code, []).append(record.area_m2)
        eligible_count = 0
        max_area_difference = 0.0
        for code, row in city.iterrows():
            computed = math.fsum(by_city.get(code, []))
            denominator = float(coverage.loc[code, 'administrative_area_m2'])
            fraction = computed / denominator
            difference = abs(computed - float(row['common_area_m2']))
            max_area_difference = max(max_area_difference, difference)
            if not math.isclose(computed, float(row['common_area_m2']), rel_tol=1e-12, abs_tol=1e-2):
                raise AssertionError('City common area mismatch: ' + code)
            if not math.isclose(fraction, float(row['common_administrative_fraction']), rel_tol=1e-12, abs_tol=1e-12):
                raise AssertionError('City fraction mismatch: ' + code)
            qualifies = fraction >= cfg['minimum_city_area_coverage_fraction']
            if bool(row['eligible']) != qualifies:
                raise AssertionError('City eligibility mismatch: ' + code)
            eligible_count += int(qualifies)
        coverage_fraction = math.fsum(area[expected]) / union_area
        if (int(expected.sum()) != support['selected_cells'] or eligible_count != support['eligible_cities']
                or not math.isclose(coverage_fraction, support['common_administrative_fraction'], rel_tol=1e-12)):
            raise AssertionError('Support summary mismatch')
        report = ROOT / 'results/reports' / (run.id + '.json')
        write_json(report, dict(status='accepted_fixed_support', support=str(support_path),
                                support_sha256=digest(support_path), registry=str(registry_path),
                                selected_cells=int(expected.sum()), candidate_cells=len(flat),
                                common_administrative_fraction=coverage_fraction,
                                eligible_cities=eligible_count, total_cities=len(city),
                                max_city_area_difference_m2=max_area_difference,
                                method='Independent integer 99% test and intersection; city sums via math.fsum',
                                passed=True))
        run.output(report)
        run.finish()
        publish(ROOT / 'data/processed/support_acceptance_current.json', report, run)
        print(str(report), flush=True)
    except BaseException as error:
        run.finish(error)
        raise


if __name__ == '__main__':
    main()
