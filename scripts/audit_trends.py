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
from scipy.stats import t as student_t

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from heat_bias.project import ROOT, Run, digest, open_pointer, publish, read_config, write_json


def scalar_estimate(years, values, confidence):
    x = np.asarray(years, dtype=float)
    y = np.asarray(values, dtype=float)
    if not np.isfinite(y).all():
        return {'status': 'incomplete'}
    n = len(y)
    x = x - x.mean()
    slope = float(np.sum(x * (y - y.mean())) / np.sum(x * x))
    residual = y - (y.mean() + slope * x)
    scores = x * residual
    variance = (n / (n - 2)) * (np.sum(scores ** 2) + np.sum(scores[1:] * scores[:-1])) / np.sum(x * x) ** 2
    if variance < -1e-20:
        raise AssertionError('Negative independently estimated variance')
    se = math.sqrt(max(0.0, variance))
    if se <= 1e-15:
        return {'status': 'degenerate_uncertainty', 'slope_pp_per_decade': slope * 1000}
    q = student_t.ppf((1 + confidence) / 2, n - 2)
    return dict(status='estimated', slope_pp_per_decade=slope * 1000, se_pp_per_decade=se * 1000,
                ci_low_pp_per_decade=(slope - q * se) * 1000,
                ci_high_pp_per_decade=(slope + q * se) * 1000,
                p_raw=2 * student_t.sf(abs(slope / se), n - 2))


def main():
    cfg = read_config()
    run = Run('independent_trend_audit', cfg)
    try:
        report_path, _ = open_pointer(ROOT / 'data/processed/trends_candidate_current.json', cfg, run)
        report = json.loads(report_path.read_text(encoding='utf-8'))
        support_path, _ = open_pointer(ROOT / 'data/processed/support_current.json', cfg, run)
        support_audit, _ = open_pointer(ROOT / 'data/processed/support_acceptance_current.json', cfg, run)
        if report['support_sha256'] != digest(support_path) or json.loads(support_audit.read_text(encoding='utf-8'))['support_sha256'] != digest(support_path):
            raise AssertionError('Trend support is not the independently accepted support')
        options = tomllib.loads((ROOT / 'config/trends.toml').read_text(encoding='utf-8'))
        if (digest(ROOT / 'config/trends.toml') != report['trend_config_sha256'] or options['hac_lags'] != 1
                or not options['small_sample_covariance_correction'] or options['minimum_years'] != 20):
            raise AssertionError('Unexpected or changed trend specification')
        for key in ('annual_table', 'trend_table'):
            if digest(Path(report[key])) != report[key + '_sha256']:
                raise AssertionError('Trend input table changed: ' + key)
        annual = pd.read_csv(report['annual_table'], dtype={'code': str})
        trend = pd.read_csv(report['trend_table'], dtype={'code': str})
        if len(report['source_years']) != 20:
            raise AssertionError('Twenty evaluation sources are required')
        for source in report['source_years']:
            if digest(Path(source['evaluation'])) != source['sha256']:
                raise AssertionError('Evaluation provenance changed')
        city_codes = sorted(annual.loc[annual['geography'] == 'city', 'code'].unique())
        selected_codes = ['ALL'] + [city_codes[i] for i in np.unique(np.linspace(0, len(city_codes) - 1, 3, dtype=int))]
        sampled = trend[trend['code'].isin(selected_codes)]
        checked = 0
        for row in sampled.itertuples(index=False):
            seq = annual[(annual['geography'] == row.geography) & (annual['code'] == row.code)
                         & (annual['utci_target_c'] == row.utci_target_c)
                         & (annual['temperature_threshold_c'] == row.temperature_threshold_c)].sort_values('year')
            if seq['year'].tolist() != list(range(cfg['start_year'], cfg['end_year'] + 1)):
                raise AssertionError('Trend series years are not complete')
            expected = scalar_estimate(seq['year'].to_numpy(), seq[row.metric].to_numpy(), options['confidence_level'])
            if expected['status'] != row.status:
                raise AssertionError('Trend status mismatch')
            for key, value in expected.items():
                if key != 'status' and not math.isclose(float(getattr(row, key)), value, rel_tol=1e-8, abs_tol=1e-11):
                    raise AssertionError(f'Trend scalar check failed: {row.code}/{row.metric}/{key}')
            checked += 1
        primary = trend.loc[trend['scope'] == 'primary_national']
        if len(primary) != 3 or set(primary['metric']) != set(options['primary_metrics']):
            raise AssertionError('Primary family does not have exactly three predefined outcomes')
        ordered = primary.sort_values('p_raw', na_position='last')
        running = 0.0
        for rank, row in enumerate(ordered.itertuples(index=False)):
            if math.isnan(row.p_raw):
                if not math.isnan(row.p_holm):
                    raise AssertionError('Missing raw p-value was assigned Holm significance')
                continue
            running = max(running, (3 - rank) * row.p_raw)
            if not math.isclose(row.p_holm, min(1.0, running), abs_tol=1e-12):
                raise AssertionError('Holm correction mismatch')
        output = ROOT / 'results/reports' / (run.id + '.json')
        write_json(output, dict(status='accepted', candidate_report=str(report_path), candidate_sha256=digest(report_path),
                                support=str(support_path), support_sha256=digest(support_path),
                                independently_checked_geographies=selected_codes, checked_trend_series=checked,
                                primary_holm_family_size=3, formula='scalar OLS and Bartlett lag-1 HAC',
                                interpretation='Pointwise intervals; annual sample n=20; previously informed exploratory reanalysis.'))
        run.output(output)
        run.finish()
        publish(ROOT / 'data/processed/trends_acceptance_current.json', output, run)
        print(str(output), flush=True)
    except BaseException as error:
        run.finish(error)
        raise


if __name__ == '__main__':
    main()
