import argparse
import json
from pathlib import Path
import sys
import tomllib

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from heat_bias.project import ROOT, Run, digest, open_pointer, publish, read_config, write_json


def report_from_run(path):
    path = Path(path).resolve()
    manifest = json.loads((ROOT / 'runs' / path.stem / 'manifest.json').read_text(encoding='utf-8'))
    output = [x for x in manifest['outputs'] if Path(x['path']).resolve() == path]
    if manifest['status'] != 'completed' or len(output) != 1 or output[0]['sha256'] != digest(path):
        raise AssertionError('Quality report is not a verified completed run output')
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--timing', type=Path, required=True)
    args = parser.parse_args()
    cfg = read_config()
    run = Run('source_quality_acceptance', cfg)
    try:
        history = report_from_run(args.history)
        timing = report_from_run(args.timing)
        for source in (history, timing):
            if digest(Path(source['table'])) != source['table_sha256']:
                raise AssertionError('Quality evidence table changed')
        frame = pd.read_csv(history['table'], keep_default_na=False)
        if len(frame) != 14610 or set(frame['variable']) != {'utci', 'mrt'} or frame.duplicated(['day','variable']).any():
            raise AssertionError('Daily thermal source history is incomplete')
        if (frame['internal'] == '').any():
            raise AssertionError('Some source histories cannot be interpreted')
        con_issue = (frame['internal'].str.contains('v1.0_con') & frame['day'].between('2021-04-29','2021-12-31'))
        int_issue = (frame['internal'].str.contains('v1.0_int') & frame['day'].between('2021-07-14','2022-02-14'))
        flagged = sorted(frame.loc[con_issue | int_issue, 'day'].unique().tolist())
        policy_path = ROOT / 'config/source_qc.toml'
        policy = tomllib.loads(policy_path.read_text(encoding='utf-8'))
        if flagged != policy['excluded_utc_days'] or flagged != ['2021-12-31']:
            raise AssertionError('Policy exclusions do not match the documented known-issue window and local histories')
        lag = pd.read_csv(timing['table'])
        if timing['status'] != 'diagnostic_not_official_comparison' or len(lag) != len(timing['days']) * len(timing['lags_hours']) * 2:
            raise AssertionError('Timing diagnostic is incomplete')
        support_path, _ = open_pointer(ROOT / 'data/processed/support_current.json', cfg, run)
        evaluations_path, _ = open_pointer(ROOT / 'data/processed/evaluation_acceptance_current.json', cfg, run)
        support = json.loads(support_path.read_text(encoding='utf-8'))
        evaluations = json.loads(evaluations_path.read_text(encoding='utf-8'))
        if (support['source_qc_sha256'] != digest(policy_path) or evaluations['support_sha256'] != digest(support_path)
                or evaluations['status'] != 'accepted_annual_evaluations'):
            raise AssertionError('Current accepted evaluations do not use this quality policy')
        excluded = {x['year']:x['utc_hours_excluded'] for x in support['source_qc_exclusions']}
        if excluded[2021] != 16 or excluded[2022] != 8 or sum(excluded.values()) != 24:
            raise AssertionError('UTC exclusion does not span the expected local-year boundary')
        for path in (args.history, args.timing, policy_path):
            run.input(Path(path))
        output = ROOT / 'results/reports' / (run.id + '.json')
        write_json(output, dict(status='accepted_for_figures', support=str(support_path), support_sha256=digest(support_path),
                                evaluation_acceptance=str(evaluations_path), evaluation_acceptance_sha256=digest(evaluations_path),
                                policy=str(policy_path), policy_sha256=digest(policy_path), excluded_utc_days=flagged,
                                history_report=str(args.history.resolve()), history_report_sha256=digest(args.history),
                                timing_report=str(args.timing.resolve()), timing_report_sha256=digest(args.timing),
                                limits='Acceptance applies to analysis after exclusion of the flagged day. '
                                       'No newly downloaded official corrected sample was available; metadata and finite timing samples '
                                       'cannot prove that every other value is error-free.'))
        run.output(output)
        run.finish()
        publish(ROOT / 'data/processed/source_version_acceptance_current.json', output, run)
        print(str(output), flush=True)
    except BaseException as error:
        run.finish(error)
        raise


if __name__ == '__main__':
    main()
