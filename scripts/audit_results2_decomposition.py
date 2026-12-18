import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import itertools
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from heat_bias.project import ROOT, Run, read_config, digest, open_pointer, write_json, publish


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def ratio(x, y):
    return np.divide(x, y, out=np.full_like(x, np.nan), where=y > 0)


def main():
    cfg = read_config()
    run = Run('results2_decomposition_independent_audit', cfg)
    try:
        summary_path, info = open_pointer(ROOT / 'results/results2/decomposition/candidate_current.json', cfg, run)
        summary = read(summary_path)
        folder = summary_path.parent
        producer = read(info['manifest'])
        known = {r['path']: r['sha256'] for r in producer['outputs']}
        for record in producer['inputs']:
            assert digest(Path(record['path'])) == record['sha256'], record['path']
        for path in known:
            assert digest(Path(path)) == known[path], path
        assert summary['tests_passed'] == 8
        run.input(summary_path)
        support = read(summary['support'])
        assert digest(Path(summary['support'])) == summary['support_sha256']
        space = read(support['spatial'])
        with np.load(support['arrays']) as z:
            selected = z['selected']
            indices = np.flatnonzero(selected)
            area = z['area_m2'][selected]
            flat = z['flat_indices'][selected]
        n = len(indices)
        rebuilt = np.zeros((2, 3, 3, n, 4))
        source_scalar_values = 0
        for item in summary['source_years']:
            path = Path(item['counts'])
            assert digest(path) == item['counts_sha256']
            run.input(path)
            with np.load(path) as z:
                np.testing.assert_array_equal(z['cell_indices'], indices)
                counts = z['counts_HLFC'][:, :, 0].astype(np.float64)
                valid = z['valid_hours'][0].astype(np.float64)
            np.testing.assert_array_equal(counts.sum(-1), np.broadcast_to(valid, counts.shape[:-1]))
            if item['year'] in summary['early_years']:
                rebuilt[0] += counts * (1 / len(summary['early_years'])) / valid[None, None, :, None]
            elif item['year'] in summary['late_years']:
                rebuilt[1] += counts * (1 / len(summary['late_years'])) / valid[None, None, :, None]
            source_scalar_values += counts.size
            run.guard.check()
        path = Path(summary['grid_period_states'])
        run.input(path)
        with np.load(path) as z:
            np.testing.assert_array_equal(z['cell_indices'], indices)
            np.testing.assert_array_equal(z['flat_index'], flat)
            endpoint_error = float(np.max(abs(z['states'] - rebuilt)))
            assert endpoint_error < 3e-15
        grids = pd.read_csv(summary['grid'])
        geographies = pd.read_csv(summary['geography'], dtype={'code': str})
        run.input(Path(summary['grid']))
        run.input(Path(summary['geography']))
        meta = pd.read_csv(summary['metadata'], dtype={'code': str})
        cities = pd.read_csv(support['cities'], dtype={'city_code': str})
        overlap = pd.read_csv(space['overlap'], dtype={'city_code': str})
        eligible = cities[cities.eligible]
        assert set(meta.code[1:]) == set(eligible.city_code) and len(meta) == 358
        lookup = {int(cell): i for i, cell in enumerate(indices)}
        overlap = overlap[overlap.cell.isin(lookup)].copy()
        overlap['position'] = overlap.cell.map(lookup)
        weights = [area / area.sum()]
        areas = [area.sum()]
        for code in meta.code[1:]:
            pieces = overlap[overlap.city_code == code]
            w = np.bincount(pieces.position.to_numpy(), weights=pieces.area_m2.to_numpy(), minlength=n)
            weights.append(w / w.sum())
            areas.append(w.sum())
        matrix = csr_matrix(np.array(weights))
        np.testing.assert_allclose(meta.area_m2, areas, rtol=2e-15, atol=.01)
        maxima = dict(endpoint_states=endpoint_error, grid_components=0., geography_components=0.,
                      geography_endpoint_rates=0., additivity=0.)
        finite_order_cells = 0
        support_change_cells = 0
        for ui, u in enumerate(cfg['utci_targets_c']):
            for ti, t in enumerate(cfg['temperature_thresholds_c']):
                a, b = rebuilt[:, ui, ti]
                p0, p1 = a[:, :2].sum(1), b[:, :2].sum(1)
                m0, m1 = ratio(a[:, 1], p0), ratio(b[:, 1], p1)
                f0 = a[:, 2] / a[:, 2:].sum(1)
                f1 = b[:, 2] / b[:, 2:].sum(1)
                both = (p0 > 0) & (p1 > 0)
                one = (p0 > 0) ^ (p1 > 0)
                expected = np.zeros((n, 3))
                old = np.stack([p0[both], m0[both], f0[both]], axis=1)
                new = np.stack([p1[both], m1[both], f1[both]], axis=1)

                for order in itertools.permutations(range(3)):
                    x = old.copy()
                    for variable in order:
                        before = x[:, 0] * x[:, 1] + (1 - x[:, 0]) * x[:, 2]
                        x[:, variable] = new[:, variable]
                        after = x[:, 0] * x[:, 1] + (1 - x[:, 0]) * x[:, 2]
                        expected[both, variable] += (after - before) / 6
                expected[~both, 0] = (b[~both, 1] - a[~both, 1]) - (p1[~both] - p0[~both]) * (f0[~both] + f1[~both]) / 2
                expected[~both, 2] = (1 - (p0[~both] + p1[~both]) / 2) * (f1[~both] - f0[~both])
                g = grids[(grids.utci_target_c == u) & (grids.temperature_threshold_c == t)].set_index('cell_index').loc[indices]
                keys = ['heat_frequency_component', 'miss_fraction_component', 'false_positive_rate_component']
                error = float(np.max(abs(g[keys].to_numpy() - expected)))
                maxima['grid_components'] = max(maxima['grid_components'], error)
                assert error < 3e-13
                assert np.array_equal(g.early_miss_fraction.isna(), p0 == 0)
                assert np.array_equal(g.late_miss_fraction.isna(), p1 == 0)
                np.testing.assert_allclose(g.early_miss_fraction, m0, atol=3e-15, equal_nan=True)
                np.testing.assert_allclose(g.late_miss_fraction, m1, atol=3e-15, equal_nan=True)
                support_effect = np.where(one, b[:, 1] - a[:, 1], 0)
                np.testing.assert_allclose(g.target_support_component, support_effect, atol=3e-15)
                np.testing.assert_array_equal(g.miss_fraction_comparable, both)
                np.testing.assert_array_equal(g.target_support_change, (p1 > 0).astype(int) - (p0 > 0).astype(int))
                change = (b[:, 1] + b[:, 2]) - (a[:, 1] + a[:, 2])
                residual = float(np.max(abs(expected.sum(1) - change)))
                maxima['additivity'] = max(maxima['additivity'], residual)
                assert residual < 3e-13
                geo = geographies[(geographies.utci_target_c == u) & (geographies.temperature_threshold_c == t)].set_index('code').loc[meta.code]
                error = float(np.max(abs(geo[[key + '_pp' for key in keys]].to_numpy() - matrix @ expected * 100)))
                maxima['geography_components'] = max(maxima['geography_components'], error)
                assert error < 3e-11
                np.testing.assert_allclose(geo.target_support_component_pp, matrix @ support_effect * 100, atol=3e-12)
                np.testing.assert_allclose(geo.delta_disagreement_pp, matrix @ change * 100, atol=3e-12)
                for period, label in [(a, 'early'), (b, 'late')]:
                    weighted = matrix @ period
                    target = weighted[:, 0] + weighted[:, 1]
                    rate = ratio(weighted[:, 1], target) * 100
                    error = float(np.nanmax(abs(geo[label + '_miss_fraction_pct'].to_numpy() - rate)))
                    maxima['geography_endpoint_rates'] = max(maxima['geography_endpoint_rates'], error)
                    assert error < 3e-10
                    np.testing.assert_allclose(geo[label + '_disagreement_pp'], weighted[:, 1:3].sum(1) * 100, atol=3e-12)
                np.testing.assert_allclose(geo.comparable_miss_fraction_area_share, matrix @ both.astype(float), atol=3e-14)
                finite_order_cells += int(both.sum())
                support_change_cells += int(one.sum())
                run.guard.check()
        for path, sha in summary['protected_sha256'].items():
            assert digest(Path(path)) == sha
        acceptance = folder / 'acceptance.json'
        report = dict(status='accepted_change_decomposition', run_id=run.id, analysis_sha256=digest(summary_path),
            input_count_scalar_values_checked=source_scalar_values, endpoint_state_values_checked=int(rebuilt.size),
            grid_rows_checked=len(grids), geography_rows_checked=len(geographies),
            six_order_grid_combinations=finite_order_cells, explicit_support_change_grid_combinations=support_change_cells,
            city_units=357, fixed_support_cells=n, thresholds=9, unit_tests_passed=8,
            maximum_errors=maxima, full_fixed_support_retained=True,
            zero_target_conditional_rates_remain_missing=True, protected_files_unchanged=True,
            method='Independent annual-count reconstruction; independent all-six-order replacement calculation; independent overlap-area aggregation.')
        write_json(acceptance, report)
        dataset = ROOT / 'data/processed/results2_decomposition' / run.id / 'dataset.json'
        write_json(dataset, dict(study_id=cfg['study_id'], status='accepted_change_decomposition',
            summary=str(summary_path), summary_sha256=digest(summary_path), acceptance=str(acceptance),
            accepted_artifacts=[dict(path=p, sha256=known[p]) for p in known if p.endswith(('.csv', '.csv.gz', '.npz'))]))
        run.output(acceptance)
        run.output(dataset)
        run.finish()
        publish(ROOT / 'results/results2/decomposition/current.json', summary_path, run,
                status='accepted_change_decomposition', acceptance=str(acceptance), dataset=str(dataset))
        open_pointer(ROOT / 'results/results2/decomposition/current.json', cfg)
        print(json.dumps(report, ensure_ascii=False))
    except BaseException as error:
        if run.record['status'] == 'running':
            run.finish(error)
        raise


if __name__ == '__main__':
    main()
