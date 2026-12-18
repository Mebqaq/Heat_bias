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

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from heat_bias.project import ROOT, Run, digest, open_pointer, publish, read_config, resolve_source, write_json


def checked_report(path):
    path = resolve_source(str(path))
    manifest = json.loads((ROOT / 'runs' / path.stem / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['status'] != 'completed':
        raise AssertionError('An audit run did not complete')
    records = [item for item in manifest['outputs'] if Path(item['path']).resolve() == path]
    if len(records) != 1 or records[0]['sha256'] != digest(path):
        raise AssertionError('Audit report is not a verified output of its run')
    return path, json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--evaluation-audit', type=Path, required=True)
    parser.add_argument('--full-grid-audit', type=Path, required=True)
    parser.add_argument('--quality-boundary-audit', type=Path, action='append', required=True)
    parser.add_argument('--edge-audit', type=Path, required=True)
    parser.add_argument('--missingness', type=Path, required=True)
    args = parser.parse_args()
    cfg = read_config()
    run = Run('evaluation_acceptance', cfg)
    try:
        support_path, _ = open_pointer(ROOT / 'data/processed/support_current.json', cfg, run)
        support_audit_path, _ = open_pointer(ROOT / 'data/processed/support_acceptance_current.json', cfg, run)
        registry_path, _ = open_pointer(ROOT / 'data/processed/evaluation_registry_current.json', cfg, run)
        registry = json.loads(registry_path.read_text(encoding='utf-8'))
        support_audit = json.loads(support_audit_path.read_text(encoding='utf-8'))
        if support_audit['status'] != 'accepted_fixed_support' or support_audit['support_sha256'] != digest(support_path):
            raise AssertionError('Independent fixed-support acceptance is missing')
        eval_path, evaluation = checked_report(args.evaluation_audit)
        full_path, full = checked_report(args.full_grid_audit)
        boundary_reports = [checked_report(path) for path in args.quality_boundary_audit]
        edge_path, edges = checked_report(args.edge_audit)
        miss_path, missing = checked_report(args.missingness)
        for path in (eval_path, full_path, edge_path, miss_path, *[x[0] for x in boundary_reports]):
            run.input(path)
        years = list(range(cfg['start_year'], cfg['end_year'] + 1))
        if (registry['status'] != 'matched_implementation_and_support' or registry['support_sha256'] != digest(support_path)
                or [x['year'] for x in registry['evaluations']] != years):
            raise AssertionError('Evaluations do not share the accepted implementation and support')
        if (evaluation['status'] != 'passed' or evaluation['support_sha256'] != digest(support_path)
                or [item['year'] for item in evaluation['checks']] != years):
            raise AssertionError('Independent evaluation audit does not cover the complete fixed study')
        for item in evaluation['checks']:
            current, _ = open_pointer(ROOT / 'data/processed' / f"evaluation_{item['year']}.json", cfg, run)
            if str(current) != item['output'] or digest(current) != item['output_sha256']:
                raise AssertionError('Audited evaluation is not the current output')
            registered = next(x for x in registry['evaluations'] if x['year'] == item['year'])
            if registered['description'] != str(current) or registered['sha256'] != digest(current):
                raise AssertionError('Evaluation no longer matches its code registry')
        first, _ = open_pointer(ROOT / 'data/processed' / f"evaluation_{cfg['start_year']}.json", cfg, run)
        if (full['status'] != 'passed' or full['year'] != cfg['start_year']
                or full['evaluation_sha256'] != digest(first) or full['support_sha256'] != digest(support_path)):
            raise AssertionError('Full-grid direct counts were not accepted')
        if {report['year'] for _, report in boundary_reports} != {2021, 2022} or len(boundary_reports) != 2:
            raise AssertionError('Full-grid checks of both quality-exclusion boundary years are required')
        for _, boundary in boundary_reports:
            current, _ = open_pointer(ROOT / 'data/processed' / f"evaluation_{boundary['year']}.json", cfg, run)
            if (boundary['status'] != 'passed' or boundary['evaluation_sha256'] != digest(current)
                    or boundary['support_sha256'] != digest(support_path)):
                raise AssertionError('A quality-boundary evaluation did not pass a full-grid audit')
        if (edges['status'] != 'passed' or edges['cases'] != 24
                or {x['year'] for x in edges['samples']} != {cfg['start_year'], cfg['end_year']}):
            raise AssertionError('Near-threshold source audit is incomplete')
        if missing['support_sha256'] != digest(support_path) or digest(Path(missing['table'])) != missing['table_sha256']:
            raise AssertionError('Missingness report does not match the fixed support')
        frame = pd.read_csv(missing['table'])
        if len(frame) != len(years) * 2 * 13:
            raise AssertionError('Missingness diagnostics are incomplete')
        count_columns = [c for c in frame.columns if c.endswith('_area_hours')]
        states = [x + '_area_hours' for x in ('joint', 'temperature_only', 'utci_only', 'neither')]
        if not np.allclose(frame[states].sum(axis=1), frame['nominal_area_hours'], rtol=1e-12, atol=0.01):
            raise AssertionError('Missingness states fail conservation')
        for (year, scope), group in frame.groupby(['year', 'scope']):
            annual = group[group['period_type'] == 'annual']
            monthly = group[group['period_type'] == 'month']
            if len(annual) != 1 or sorted(monthly['period_value'].tolist()) != list(range(1, 13)):
                raise AssertionError('Missingness calendar groups are incomplete')
            a = annual.iloc[0]
            for col in count_columns:
                if not math.isclose(float(a[col]), float(monthly[col].sum()), rel_tol=1e-12, abs_tol=0.1):
                    raise AssertionError('Monthly missingness does not sum to annual: ' + col)
            if scope == 'fixed_common_grid' and a['effective_joint_fraction_of_calendar'] < cfg['minimum_annual_valid_fraction'] - 1e-12:
                raise AssertionError('Accepted support fails annual area-mean completeness')
            expected_missing = 8 if year == cfg['start_year'] else 0
            if not math.isclose(float(a['source_timestamp_missing_area_hours']),
                                float(a['area_m2']) * expected_missing, rel_tol=1e-12, abs_tol=0.1):
                raise AssertionError('Missing source timestamps do not match calendar boundary')
            support=json.loads(support_path.read_text(encoding='utf-8'))
            policy=tomllib.loads(Path(support['source_qc']).read_text(encoding='utf-8'))
            local=np.arange(np.datetime64(f'{year}-01-01','h'),np.datetime64(f'{year+1}-01-01','h'),np.timedelta64(1,'h'))
            utc_days=(local-np.timedelta64(cfg['utc_offset_hours'],'h')).astype('datetime64[D]')
            excluded=int(np.isin(utc_days,np.asarray(policy['excluded_utc_days'],dtype='datetime64[D]')).sum())
            if not math.isclose(float(a['source_qc_excluded_area_hours']),float(a['area_m2'])*excluded,rel_tol=1e-12,abs_tol=0.1):
                raise AssertionError('Quality-excluded UTC hours do not match the recorded policy')
            if not 0<=a['joint_source_qc_excluded_area_hours']<=a['joint_area_hours']+0.1:
                raise AssertionError('Excluded joint hours are not a subset of raw joint hours')
            for var, thresholds, counterpart in (('air', cfg['temperature_thresholds_c'], 'utci'),
                                                   ('utci', cfg['utci_targets_c'], 'air')):
                for threshold in thresholds:
                    prefix = f'{var}_ge_{threshold:g}'
                    observed = float(a[prefix + '_observed_area_hours'])
                    absent = float(a[prefix + f'_{counterpart}_missing_area_hours'])
                    if absent < 0 or absent > observed + 0.1:
                        raise AssertionError('High-temperature missingness is not a subset')
        output = ROOT / 'results/reports' / (run.id + '.json')
        write_json(output, dict(status='accepted_annual_evaluations', years=years,
                                support=str(support_path), support_sha256=digest(support_path),
                                evaluation_sources=[dict(year=x['year'], description=x['output'], sha256=x['output_sha256']) for x in evaluation['checks']],
                                independent_support_audit=str(support_audit_path),
                                evaluation_registry=str(registry_path), evaluation_registry_sha256=digest(registry_path),
                                independent_evaluation_audit=str(eval_path), evaluation_audit_sha256=digest(eval_path),
                                full_grid_audit=str(full_path), full_grid_audit_sha256=digest(full_path),
                                quality_boundary_audits=[dict(path=str(path), sha256=digest(path)) for path,_ in boundary_reports],
                                independent_threshold_edge_audit=str(edge_path), edge_audit_sha256=digest(edge_path),
                                missingness_report=str(miss_path), missingness_report_sha256=digest(miss_path),
                                note='Nine threshold combinations; main denominator all jointly valid hours; annual comparisons use fixed spatial weights.'))
        run.output(output)
        run.finish()
        publish(ROOT / 'data/processed/evaluation_acceptance_current.json', output, run)
        print(str(output), flush=True)
    except BaseException as error:
        run.finish(error)
        raise


if __name__ == '__main__':
    main()
