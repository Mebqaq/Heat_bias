import os
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import json
import logging
import shutil
import sys
import tomllib
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from heat_bias.project import ROOT, Run, read_config, digest, open_pointer, write_json, publish, load_generated
from heat_bias.change_decomposition import decompose
from analyze_results3 import geography

PROTOCOL = ROOT / 'config/results2_decomposition.toml'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def checked(path, expected, run):
    path = Path(path)
    run.input(path)
    assert run.record['inputs'][-1]['sha256'] == expected, path
    return path


def csv(frame, path):
    temporary = path.with_name(path.name + '.partial')
    frame.to_csv(temporary, index=False, encoding='utf-8', compression='gzip' if path.suffix == '.gz' else None)
    os.replace(temporary, path)


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    cfg = read_config()
    run = Run('results2_change_decomposition', cfg)
    out = ROOT / 'results/results2/decomposition' / run.id
    data = ROOT / 'data/interim/results2_decomposition' / run.id
    out.mkdir(parents=True)
    data.mkdir(parents=True)
    try:
        protocol = tomllib.loads(PROTOCOL.read_text(encoding='utf-8'))
        run.input(PROTOCOL)
        shutil.copyfile(PROTOCOL, run.directory / PROTOCOL.name)
        early, late = protocol['early_years'], protocol['late_years']
        assert early == list(range(2006, 2011)) and late == list(range(2021, 2026))
        with (run.directory / 'tests.log').open('w', encoding='utf-8') as stream:
            suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern='test_change_decomposition.py')
            test = unittest.TextTestRunner(stream=stream, verbosity=2).run(suite)
        assert test.wasSuccessful() and test.testsRun == 8
        run.output(run.directory / 'tests.log')
        support_path, _ = open_pointer(ROOT / 'data/processed/support_current.json', cfg, run)
        support = read(support_path)
        run.input(support_path)
        support_acceptance, _ = open_pointer(ROOT / 'data/processed/support_acceptance_current.json', cfg, run)
        run.input(support_acceptance)
        checked(support['arrays'], support['arrays_sha256'], run)
        space_path = checked(support['spatial'], support['spatial_sha256'], run)
        space = read(space_path)
        checked(space['arrays'], space['arrays_sha256'], run)
        with np.load(support['arrays']) as z:
            selected, flat = z['selected'], z['flat_indices'][z['selected']]
            area = z['area_m2'][selected]
        indices = np.flatnonzero(selected)
        n = len(indices)
        meta, wm, areas = geography(support, space, selected, run)
        assert n == 14783 and len(meta) == 358
        with np.load(space['arrays']) as z:
            lon = z['longitude'][flat % len(z['longitude'])]
            lat = z['latitude'][flat // len(z['longitude'])]
        registry_path, _ = open_pointer(ROOT / 'data/processed/evaluation_registry_current.json', cfg, run)
        acceptance_path, _ = open_pointer(ROOT / 'data/processed/evaluation_acceptance_current.json', cfg, run)
        run.input(registry_path)
        run.input(acceptance_path)
        registry, acceptance = read(registry_path), read(acceptance_path)
        assert registry['status'] == 'matched_implementation_and_support'
        assert acceptance['status'] == 'accepted_annual_evaluations'
        assert registry['support_sha256'] == acceptance['support_sha256'] == digest(support_path)
        accepted = {r['year']: r for r in acceptance['evaluation_sources']}
        trend_audit_path, _ = open_pointer(ROOT / 'data/processed/trends_acceptance_current.json', cfg, run)
        trend_audit = read(trend_audit_path)
        run.input(trend_audit_path)
        TREND_REPORT = load_generated('data/processed/trends_candidate_current.json', cfg, run)
        ANNUAL = Path(read(TREND_REPORT)['annual_table'])
        checked(TREND_REPORT, trend_audit['candidate_sha256'], run)
        checked(ANNUAL, read(TREND_REPORT)['annual_table_sha256'], run)
        annual = pd.read_csv(ANNUAL, dtype={'code': str}).set_index(['year', 'utci_target_c', 'temperature_threshold_c', 'code'])
        period = np.zeros((2, 3, 3, n, 4))
        source_years, annual_errors = [], []
        annual_geo = []
        for item in registry['evaluations']:
            year = item['year']
            assert accepted[year]['sha256'] == item['sha256']
            desc = checked(item['description'], item['sha256'], run)
            evaluation = read(desc)
            assert evaluation['year'] == year and evaluation['support_sha256'] == digest(support_path)
            assert evaluation['utci_targets_c'] == cfg['utci_targets_c']
            assert evaluation['temperature_thresholds_c'] == cfg['temperature_thresholds_c']
            assert evaluation['periods'][0] == ['annual', 0]
            path = checked(evaluation['counts'], evaluation['counts_sha256'], run)
            with np.load(path) as z:
                assert np.array_equal(z['cell_indices'], indices)
                counts = z['counts_HLFC'][:, :, 0].astype(float)
                valid = z['valid_hours'][0].astype(float)
            assert np.array_equal(counts.sum(-1), np.broadcast_to(valid, counts.shape[:-1]))
            assert np.all(valid > 0)
            shares = counts / valid[None, None, :, None]
            if year in early:
                period[0] += shares / len(early)
            elif year in late:
                period[1] += shares / len(late)
            geo = np.moveaxis((wm @ np.moveaxis(shares, -2, 0).reshape(n, -1)).reshape(len(meta), 3, 3, 4), 0, -2)
            annual_geo.append(geo)
            for ui, u in enumerate(cfg['utci_targets_c']):
                for ti, t in enumerate(cfg['temperature_thresholds_c']):
                    old = annual.loc[(year, u, t)].reindex(meta.code)
                    expected = old[['hit_share', 'missed_share', 'false_share', 'correct_rejection_share']].to_numpy()
                    error = float(np.max(np.abs(geo[ui, ti] - expected)))
                    assert error < 3e-12, (year, u, t, error)
                    annual_errors.append(error)
            source_years.append(dict(year=year, description=str(desc), description_sha256=digest(desc),
                                     counts=str(path), counts_sha256=digest(path)))
            run.guard.check()
            logging.info('Verified annual states and fixed geography: %s', year)
        assert [r['year'] for r in source_years] == list(range(2006, 2026))
        annual_geo = np.stack(annual_geo)
        intermediate = data / 'period_grid_shares.npz'
        np.savez_compressed(intermediate, states=period, cell_indices=indices, flat_index=flat,
                            longitude=lon, latitude=lat, area_m2=area)
        run.output(intermediate)
        pd.DataFrame(meta).assign(area_m2=areas).to_csv(out / 'geography_metadata.csv', index=False)
        grid_frames, geography_rows = [], []
        for ui, u in enumerate(cfg['utci_targets_c']):
            for ti, t in enumerate(cfg['temperature_thresholds_c']):
                decomposition = decompose(period[0, ui, ti], period[1, ui, ti])
                grid = pd.DataFrame(dict(cell_index=indices, flat_index=flat, longitude=lon, latitude=lat,
                    area_m2=area, utci_target_c=u, temperature_threshold_c=t, **decomposition))
                grid_frames.append(grid)
                geo_states = np.stack([wm @ period[k, ui, ti] for k in range(2)])
                weighted_fields = {key: np.asarray(wm @ value) for key, value in decomposition.items()
                                   if key.endswith('_component') or key in
                                   ['early_disagreement', 'late_disagreement', 'delta_disagreement', 'delta_missed_share',
                                    'delta_false_share', 'additivity_residual']}
                comparable = np.asarray(wm @ decomposition['miss_fraction_comparable'].astype(float))
                appearance = np.asarray(wm @ (decomposition['target_support_change'] == 1).astype(float))
                disappearance = np.asarray(wm @ (decomposition['target_support_change'] == -1).astype(float))
                for gi, row in enumerate(meta.to_dict('records')):
                    record = dict(**row, geography='national' if gi == 0 else 'city', area_m2=float(areas[gi]),
                                  utci_target_c=u, temperature_threshold_c=t,
                                  comparable_miss_fraction_area_share=float(comparable[gi]),
                                  target_appearance_area_share=float(appearance[gi]), target_disappearance_area_share=float(disappearance[gi]))
                    for key, values in weighted_fields.items():
                        record[key + '_pp'] = float(values[gi] * 100)
                    for k, name in enumerate(['early', 'late']):
                        h, l, f, c = geo_states[k, gi]
                        record[name + '_heat_share_pct'] = (h + l) * 100
                        record[name + '_miss_fraction_pct'] = l / (h + l) * 100 if h + l > 0 else np.nan
                        record[name + '_false_positive_rate_pct'] = f / (f + c) * 100
                    old = annual.loc[(slice(None), u, t, row['code']), :].reset_index().set_index('year')
                    for label, years in [('early', early), ('late', late)]:
                        values = old.loc[years, 'miss_fraction'].to_numpy()
                        record[label + '_annual_mean_miss_fraction_pct'] = np.mean(values) * 100 if np.isfinite(values).all() else np.nan
                    geography_rows.append(record)
        grids, geographies = pd.concat(grid_frames, ignore_index=True), pd.DataFrame(geography_rows)
        assert len(grids) == 133047 and len(geographies) == 3222
        csv(grids, out / 'grid_decomposition_nine_thresholds.csv.gz')
        csv(geographies, out / 'geography_decomposition_nine_thresholds.csv')
        primary = geographies[(geographies.utci_target_c == 35) & (geographies.temperature_threshold_c == 35)]
        csv(primary, out / 'geography_decomposition_35_35.csv')
        national = geographies[geographies.code == 'ALL']
        csv(national, out / 'national_decomposition_nine_thresholds.csv')
        summary = dict(status='computed_pending_independent_decomposition_audit', run_id=run.id,
            protocol=protocol, protocol_sha256=digest(PROTOCOL), support=str(support_path), support_sha256=digest(support_path),
            cells=n, city_units=357, threshold_combinations=9, early_years=early, late_years=late,
            source_years=source_years, geography=str(out / 'geography_decomposition_nine_thresholds.csv'),
            grid=str(out / 'grid_decomposition_nine_thresholds.csv.gz'), grid_period_states=str(intermediate),
            national=str(out / 'national_decomposition_nine_thresholds.csv'), metadata=str(out / 'geography_metadata.csv'),
            annual_inputs=str(ANNUAL), tests_passed=test.testsRun,
            max_annual_geography_state_error=max(annual_errors),
            max_grid_additivity_residual=float(np.max(abs(grids.additivity_residual))),
            protected_sha256={},
            interpretation='Three accounting terms in pp, not causal drivers or slope contributions. Target support change is retained separately inside frequency. Endpoint conditional rates are ratios of mean annual state shares, not means of annual conditional rates.')
        write_json(out / 'summary.json', summary)
        for path in out.iterdir():
            run.output(path)
        run.finish()
        publish(ROOT / 'results/results2/decomposition/candidate_current.json', out / 'summary.json', run,
                status='pending_independent_audit')
        result = primary[primary.code == 'ALL'][['early_disagreement_pp', 'late_disagreement_pp',
            'delta_disagreement_pp', 'heat_frequency_component_pp', 'miss_fraction_component_pp',
            'false_positive_rate_component_pp', 'target_support_component_pp']].to_dict('records')[0]
        print(json.dumps(dict(status='computed', run_id=run.id, folder=str(out), national_35_35=result), ensure_ascii=False))
    except BaseException as error:
        if run.record['status'] == 'running':
            run.finish(error)
        raise


if __name__ == '__main__':
    main()
