import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from heat_bias.project import read_config


def run(script, *args, report=False):
    command = [sys.executable, '-B', str(ROOT / 'scripts' / (script + '.py')), *map(str, args)]
    env = os.environ | {'PYTHONUTF8': '1', 'PYTHONPATH': str(ROOT / 'src')}
    print('Running', script, *args, flush=True)
    if not report:
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        return None
    with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, text=True, encoding='utf-8') as process:
        last = ''
        for line in process.stdout:
            print(line, end='', flush=True)
            if line.strip():
                last = line.strip()
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, command)
    path = Path(last)
    if not path.is_file() or path.suffix != '.json':
        raise RuntimeError(f'{script} did not return a report path')
    return path


def prepare():
    cfg = read_config()
    years = range(cfg['start_year'], cfg['end_year'] + 1)
    run('study', 'inventory')
    run('study', 'weights')
    pilot_manifest = run('study', 'pilot', report=True)
    pilot_record = json.loads(pilot_manifest.read_text(encoding='utf-8'))
    pilot_report = next(Path(item['path']) for item in pilot_record['outputs'] if item['path'].endswith('.json'))
    pilot_audit = run('audit_pilot', report=True)
    run('accept_pilot_release', '--pilot-report', pilot_report, '--audit-report', pilot_audit)
    for year in years:
        run('study', 'pairs', '--year', year)
    run('verify_pair_registry')
    run('study', 'support')
    run('audit_support')
    for year in years:
        run('study', 'evaluate', '--year', year)
    run('verify_evaluation_registry')
    year_flags = [item for year in years for item in ('--year', year)]
    evaluation = run('audit_evaluation', *year_flags, report=True)
    full = run('audit_evaluation_full', '--year', years.start, report=True)
    boundary_flags = []
    for year in (2021, 2022):
        path = run('audit_evaluation_full', '--year', year, report=True)
        boundary_flags.extend(('--quality-boundary-audit', path))
    edges = run('audit_threshold_edges', report=True)
    missing = run('analyze_missingness', report=True)
    run('accept_evaluations', '--evaluation-audit', evaluation,
        '--full-grid-audit', full, *boundary_flags, '--edge-audit', edges, '--missingness', missing)
    run('inventory_environment')
    history = run('audit_full_product_history', report=True)
    timing = run('audit_2021_time_alignment', report=True)
    run('accept_source_quality', '--history', history, '--timing', timing)
    run('analyze_trends')
    run('audit_trends')


def spatial():
    run('summarize_spatial_identification')
    run('audit_spatial_identification')
    run('analyze_results1')


def change():
    run('analyze_results2_decomposition')
    run('audit_results2_decomposition')


def persistence():
    hourly = run('analyze_results3', report=True)
    run('audit_results3', hourly)
    run('prepare_results3_cases')
    daily = run('analyze_results3_daily', report=True)
    run('audit_results3_daily', daily)


def weather():
    run('analyze_results4_formula')
    summary = run('analyze_results4_environment', report=True)
    run('audit_results4', '--environment', summary.parent)
    run('summarize_results4_combinations', summary.parent)
    run('review_results4_case_selection')


def main():
    stages = dict(prepare=prepare, spatial=spatial, change=change, persistence=persistence, weather=weather)
    parser = argparse.ArgumentParser(description='Reproduce the data processing and manuscript analyses.')
    parser.add_argument('stage', choices=['all', 'formula', *stages])
    stage = parser.parse_args().stage
    if stage == 'formula':
        run('analyze_results4_formula')
        run('audit_results4')
    elif stage == 'all':
        for process in stages.values():
            process()
    else:
        stages[stage]()


if __name__ == '__main__':
    main()
