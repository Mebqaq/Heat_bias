import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '1'

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from heat_bias.project import load_generated
from heat_bias.project import (ROOT, Run, digest, open_pointer, read_config,
                               write_json)
from heat_bias import results1 as r1

PRIMARY = (35.0, 35.0)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_csv(frame, path):
    path = Path(path)
    temporary = path.with_name(path.name + '.partial')
    frame.to_csv(temporary, index=False, encoding='utf-8', na_rep='')
    os.replace(temporary, path)
    return path


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if value is None or isinstance(value, str):
        return value
    raise TypeError(f'Unsupported summary value: {type(value)!r}')


def records(frame):
    return [{str(key): jsonable(item) for key, item in row.items()}
            for row in frame.to_dict('records')]


def mean_defined(values, axis=0):
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    count = finite.sum(axis=axis)
    total = np.where(finite, values, 0.0).sum(axis=axis)
    mean = np.divide(total, count, out=np.full(np.shape(total), np.nan),
                     where=count > 0)
    return mean, count


def load_verified_inputs(cfg, run):

    evidence = {}
    for path in (SUMMARY_REPORT, SUMMARY_AUDIT, TREND_REPORT, TREND_AUDIT,
                 EVALUATION_ACCEPTANCE, SOURCE_QUALITY, GRID_TABLE, CITY_TABLE,
                 ANNUAL_TABLE):
        require(Path(path).is_file(), f'Missing accepted input: {path}')
        run.input(path)
    summary = json.loads(SUMMARY_REPORT.read_text(encoding='utf-8'))
    summary_audit = json.loads(SUMMARY_AUDIT.read_text(encoding='utf-8'))
    trend = json.loads(TREND_REPORT.read_text(encoding='utf-8'))
    trend_audit = json.loads(TREND_AUDIT.read_text(encoding='utf-8'))
    evaluation_acceptance = json.loads(EVALUATION_ACCEPTANCE.read_text(encoding='utf-8'))
    source_quality = json.loads(SOURCE_QUALITY.read_text(encoding='utf-8'))

    require(summary_audit['candidate_sha256'] == digest(SUMMARY_REPORT),
            'Spatial summary does not match its independent audit')
    require(str(summary_audit['status']).startswith('passed'),
            'Spatial summary audit did not pass')
    require(Path(summary_audit['candidate']).resolve() == SUMMARY_REPORT.resolve(),
            'Spatial audit points to a different candidate')
    require(trend_audit['candidate_sha256'] == digest(TREND_REPORT),
            'Annual trend report does not match its independent audit')
    require(trend_audit['status'] == 'accepted', 'Annual trend audit did not pass')
    require(evaluation_acceptance['status'] == 'accepted_annual_evaluations',
            'Annual evaluations were not accepted')
    require(source_quality['status'] == 'accepted_for_figures',
            'Source-quality acceptance is not usable')

    require(digest(GRID_TABLE) == summary['grid_table_sha256'],
            'Grid table checksum mismatch')
    require(digest(CITY_TABLE) == summary['city_table_sha256'],
            'City table checksum mismatch')
    require(digest(TREND_REPORT) == summary['trend_report_sha256'],
            'Trend report checksum mismatch')
    require(digest(ANNUAL_TABLE) == trend['annual_table_sha256'],
            'Annual metrics table checksum mismatch')
    require(digest(EVALUATION_ACCEPTANCE) == source_quality['evaluation_acceptance_sha256'],
            'Evaluation acceptance checksum mismatch')
    require(evaluation_acceptance['support_sha256'] == summary['support_sha256'],
            'Evaluation acceptance and spatial summary use different support')
    require(source_quality['support_sha256'] == summary['support_sha256'],
            'Source-quality acceptance and spatial summary use different support')

    pointer_paths = {
        'support_acceptance': ROOT / 'data/processed/support_acceptance_current.json',
        'source_version_acceptance': ROOT / 'data/processed/source_version_acceptance_current.json',
        'evaluation_acceptance': ROOT / 'data/processed/evaluation_acceptance_current.json',
        'trends_acceptance': ROOT / 'data/processed/trends_acceptance_current.json',
    }
    pointer_artifacts = {}
    for key, pointer in pointer_paths.items():
        artifact, info = open_pointer(pointer, cfg, run)
        pointer_artifacts[key] = artifact
        evidence[key + '_pointer'] = dict(path=str(pointer), sha256=digest(pointer))
        evidence[key + '_artifact'] = dict(path=str(artifact), sha256=digest(artifact))
    require(digest(pointer_artifacts['evaluation_acceptance']) == digest(EVALUATION_ACCEPTANCE),
            'Evaluation acceptance pointer and report disagree')
    require(digest(pointer_artifacts['source_version_acceptance']) == digest(SOURCE_QUALITY),
            'Source-quality pointer and report disagree')
    require(digest(pointer_artifacts['trends_acceptance']) == digest(TREND_AUDIT),
            'Trend acceptance pointer and audit disagree')
    support_audit = json.loads(pointer_artifacts['support_acceptance'].read_text(encoding='utf-8'))
    require(support_audit['status'] == 'accepted_fixed_support', 'Support audit did not pass')
    require(support_audit['support_sha256'] == summary['support_sha256'],
            'Support audit and spatial summary disagree')

    support_path = Path(summary['support'])
    support = json.loads(support_path.read_text(encoding='utf-8'))
    require(digest(support_path) == summary['support_sha256'],
            'Fixed support checksum mismatch')
    require(digest(Path(support['arrays'])) == support['arrays_sha256'],
            'Fixed support arrays checksum mismatch')
    require(digest(Path(support['cities'])) == support['cities_sha256'],
            'City eligibility checksum mismatch')
    spatial_path = Path(support['spatial'])
    require(digest(spatial_path) == support['spatial_sha256'],
            'Spatial weights checksum mismatch')
    spatial = json.loads(spatial_path.read_text(encoding='utf-8'))
    require(digest(Path(spatial['arrays'])) == spatial['arrays_sha256'],
            'Spatial array checksum mismatch')
    require(len(summary['source_years']) == cfg['end_year'] - cfg['start_year'] + 1,
            'Spatial summary does not contain every study year')
    require([item['year'] for item in summary['source_years']]
            == list(range(cfg['start_year'], cfg['end_year'] + 1)),
            'Spatial summary years are incomplete or out of order')
    accepted_sources = {item['year']: item for item in evaluation_acceptance['evaluation_sources']}
    source_evidence = []
    for item in summary['source_years']:
        year = item['year']
        evaluation_path = Path(item['evaluation'])
        counts_path = Path(item['counts'])
        require(digest(evaluation_path) == item['sha256'],
                f'Year {year} evaluation checksum mismatch')
        require(digest(counts_path) == item['counts_sha256'],
                f'Year {year} grid-count checksum mismatch')
        require(accepted_sources[year]['sha256'] == item['sha256'],
                f'Year {year} evaluation is not the accepted input')
        meta = json.loads(evaluation_path.read_text(encoding='utf-8'))
        require(meta['year'] == year and meta['support_sha256'] == summary['support_sha256'],
                f'Year {year} evaluation metadata mismatch')
        require(meta['utci_targets_c'] == cfg['utci_targets_c']
                and meta['temperature_thresholds_c'] == cfg['temperature_thresholds_c'],
                f'Year {year} thresholds differ from study configuration')
        require(meta['periods'][0] == ['annual', 0], f'Year {year} annual period missing')
        require(Path(meta['counts']).resolve() == counts_path.resolve(),
                f'Year {year} count path mismatch')
        run.input(evaluation_path)
        run.input(counts_path)
        source_evidence.append(dict(
            year=year,
            evaluation=dict(path=str(evaluation_path), sha256=digest(evaluation_path)),
            counts=dict(path=str(counts_path), sha256=digest(counts_path))))
    for path in (support_path, Path(support['arrays']), Path(support['cities']),
                 spatial_path, Path(spatial['arrays'])):
        run.input(path)

    evidence.update(dict(
        summary_report=dict(path=str(SUMMARY_REPORT), sha256=digest(SUMMARY_REPORT)),
        summary_audit=dict(path=str(SUMMARY_AUDIT), sha256=digest(SUMMARY_AUDIT)),
        trend_report=dict(path=str(TREND_REPORT), sha256=digest(TREND_REPORT)),
        trend_audit=dict(path=str(TREND_AUDIT), sha256=digest(TREND_AUDIT)),
        annual_table=dict(path=str(ANNUAL_TABLE), sha256=digest(ANNUAL_TABLE)),
        grid_table=dict(path=str(GRID_TABLE), sha256=digest(GRID_TABLE)),
        city_table=dict(path=str(CITY_TABLE), sha256=digest(CITY_TABLE)),
        support=dict(path=str(support_path), sha256=digest(support_path)),
        support_arrays=dict(path=str(support['arrays']), sha256=digest(Path(support['arrays']))),
        city_eligibility=dict(path=str(support['cities']), sha256=digest(Path(support['cities']))),
        spatial=dict(path=str(spatial_path), sha256=digest(spatial_path)),
        spatial_arrays=dict(path=str(spatial['arrays']), sha256=digest(Path(spatial['arrays']))),
        source_years=source_evidence,
    ))
    return dict(summary=summary, trend=trend, support=support, spatial=spatial,
                evidence=evidence, summary_audit=summary_audit, trend_audit=trend_audit,
                evaluation_acceptance=evaluation_acceptance, source_quality=source_quality)


def load_counts(summary, cfg, cell_indices):
    counts_list, valid_list = [], []
    for item in summary['source_years']:
        with np.load(item['counts']) as handle:
            require(np.array_equal(handle['cell_indices'], cell_indices),
                    f"Year {item['year']} fixed support differs")
            counts = handle['counts_HLFC'][:, :, 0, :, :].astype(np.int32)
            valid = handle['valid_hours'][0, :].astype(np.int32)
        require(np.array_equal(counts.sum(axis=-1),
                               np.broadcast_to(valid, counts.shape[:-1])),
                f"Year {item['year']} four states do not sum to valid hours")
        counts_list.append(counts)
        valid_list.append(valid)
    return np.stack(counts_list), np.stack(valid_list)


def verify_against_accepted_tables(counts, valid, area_w, grid, annual, cfg, years,
                                   cell_indices):

    targets = cfg['utci_targets_c']
    thresholds = cfg['temperature_thresholds_c']
    wn = area_w / area_w.sum()
    national = annual[(annual['geography'] == 'national')]
    require(len(national) == len(years) * len(targets) * len(thresholds),
            'National annual table is incomplete')
    national_error = 0.0
    grid_mean_error = 0.0
    grid_pooled_error = 0.0
    grid_count_error = 0
    for i, target in enumerate(targets):
        for j, threshold in enumerate(thresholds):
            subset = grid[(grid['utci_target_c'] == target)
                          & (grid['temperature_threshold_c'] == threshold)]
            require(len(subset) == len(area_w), 'Grid table is incomplete')
            subset = subset.sort_values('domain_cell')
            require(np.array_equal(subset['domain_cell'].to_numpy(), cell_indices),
                    'Grid table cell order differs')
            group = national[(national['utci_target_c'] == target)
                             & (national['temperature_threshold_c'] == threshold)]
            require(len(group) == len(years), 'National series is incomplete')
            group = group.sort_values('year')
            for y, year in enumerate(years):
                H, L, F, C = (counts[y, i, j, :, k].astype(float) for k in range(4))
                V = valid[y].astype(float)
                cell_rates = np.stack((H / V, L / V, F / V, C / V), axis=-1)
                rates = wn @ cell_rates
                derived = dict(
                    heat_share=rates[0] + rates[1], missed_share=rates[1],
                    false_share=rates[2], disagreement_all_hours=rates[1] + rates[2],
                    miss_fraction=rates[1] / (rates[0] + rates[1])
                    if rates[0] + rates[1] > 0 else np.nan,
                    false_positive_rate=rates[2] / (rates[2] + rates[3])
                    if rates[2] + rates[3] > 0 else np.nan)
                row = group[group['year'] == year].iloc[0]
                for key, value in derived.items():
                    if np.isfinite(value) and np.isfinite(row[key]):
                        national_error = max(national_error, abs(value - row[key]))
                    else:
                        require(np.isnan(value) and np.isnan(row[key]),
                                f'National {year} {target}/{threshold} {key} definition differs')
            H = counts[:, i, j, :, 0].astype(float)
            L = counts[:, i, j, :, 1].astype(float)
            F = counts[:, i, j, :, 2].astype(float)
            C = counts[:, i, j, :, 3].astype(float)
            V = valid.astype(float)
            values = dict(
                heat_share=(H + L) / V, missed_share=L / V, false_share=F / V,
                disagreement_all_hours=(L + F) / V,
                miss_fraction=np.divide(L, H + L, out=np.full_like(L, np.nan),
                                        where=(H + L) > 0),
                false_positive_rate=np.divide(F, F + C, out=np.full_like(F, np.nan),
                                              where=(F + C) > 0))
            for key, value in values.items():
                mean, defined = mean_defined(value, axis=0)
                table_mean = subset['annual_mean_' + key].to_numpy()
                good = np.isfinite(mean) & np.isfinite(table_mean)
                require(np.array_equal(np.isfinite(mean), np.isfinite(table_mean)),
                        f'Grid {key} definition mismatch')
                grid_mean_error = max(grid_mean_error,
                                      float(np.max(np.abs(mean[good] - table_mean[good]))))
                require(np.array_equal(defined, subset['defined_years_' + key].to_numpy()),
                        f'Grid {key} defined-year mismatch')
            Hsum, Lsum, Fsum, Csum, Vsum = (x.sum(axis=0) for x in (H, L, F, C, V))
            require(np.array_equal(Hsum, subset['hit_hours'].to_numpy())
                    and np.array_equal(Lsum, subset['missed_hours'].to_numpy())
                    and np.array_equal(Fsum, subset['false_hours'].to_numpy())
                    and np.array_equal(Csum, subset['correct_hours'].to_numpy())
                    and np.array_equal(Vsum, subset['valid_hours'].to_numpy()),
                    'Grid totals differ from yearly counts')
            grid_count_error = max(grid_count_error,
                                   int(np.max(np.abs(Hsum - subset['hit_hours'].to_numpy()))))


            pooled = dict(
                miss_fraction=np.divide(L.sum(axis=0), (H + L).sum(axis=0),
                                        out=np.full(L.shape[1], np.nan),
                                        where=(H + L).sum(axis=0) > 0),
                false_positive_rate=np.divide(F.sum(axis=0), (F + C).sum(axis=0),
                                              out=np.full(F.shape[1], np.nan),
                                              where=(F + C).sum(axis=0) > 0))
            for key, value in pooled.items():
                table_value = subset['pooled_' + key].to_numpy()
                require(np.array_equal(np.isfinite(value), np.isfinite(table_value)),
                        f'Grid pooled {key} definition differs')
                good = np.isfinite(value)
                grid_pooled_error = max(
                    grid_pooled_error, float(np.max(np.abs(value[good] - table_value[good]))))
    require(national_error < 1e-12, 'National annual reconstruction exceeds tolerance')
    require(grid_mean_error < 1e-12, 'Grid annual means exceed tolerance')
    require(grid_pooled_error < 1e-12, 'Grid pooled rates exceed tolerance')
    require(grid_count_error == 0, 'Grid integer totals differ')
    return dict(max_abs_national_annual_reconstruction_error=national_error,
                max_abs_grid_annual_mean_error=grid_mean_error,
                max_abs_grid_pooled_rate_error=grid_pooled_error,
                max_abs_grid_integer_count_error=grid_count_error,
                national_and_grid_inputs_reproduced=True)


def national_table(counts, valid, area_w, grid, annual, cfg, years):
    targets = cfg['utci_targets_c']
    thresholds = cfg['temperature_thresholds_c']
    national = annual[annual['geography'] == 'national']
    rows = []
    for i, target in enumerate(targets):
        for j, threshold in enumerate(thresholds):
            group = national[(national['utci_target_c'] == target)
                             & (national['temperature_threshold_c'] == threshold)].sort_values('year')
            subset = grid[(grid['utci_target_c'] == target)
                          & (grid['temperature_threshold_c'] == threshold)
                          ].sort_values('domain_cell')
            H = counts[:, i, j, :, 0].astype(float)
            L = counts[:, i, j, :, 1].astype(float)
            F = counts[:, i, j, :, 2].astype(float)
            C = counts[:, i, j, :, 3].astype(float)
            V = valid.astype(float)
            row = dict(utci_target_c=float(target), temperature_threshold_c=float(threshold),
                       years=len(years), national_area_m2=float(group['area_m2'].iloc[0]))
            for metric in r1.METRICS:
                row['annual_mean_' + metric] = float(group[metric].mean())
                row['defined_years_' + metric] = int(group[metric].notna().sum())
            pooled = dict(
                heat_share=r1.area_ratio(H.sum(0) + L.sum(0), V.sum(0), area_w),
                missed_share=r1.area_ratio(L.sum(0), V.sum(0), area_w),
                false_share=r1.area_ratio(F.sum(0), V.sum(0), area_w),
                disagreement_all_hours=r1.area_ratio(L.sum(0) + F.sum(0), V.sum(0), area_w),
                miss_fraction=r1.area_ratio(L.sum(0), H.sum(0) + L.sum(0), area_w),
                false_positive_rate=r1.area_ratio(F.sum(0), F.sum(0) + C.sum(0), area_w))
            for metric, value in pooled.items():
                row['pooled_' + metric] = float(value)
            row['pooled_valid_area_hours'] = float(np.sum(area_w * V.sum(0)))
            row['pooled_target_area_hours'] = float(np.sum(area_w * (H.sum(0) + L.sum(0))))
            row['pooled_nontarget_area_hours'] = float(np.sum(area_w * (F.sum(0) + C.sum(0))))
            target_years = subset['defined_years_miss_fraction'].to_numpy()
            row['area_share_target_any_year'] = float(
                area_w[target_years > 0].sum() / area_w.sum())
            row['area_share_target_all_20_years'] = float(
                area_w[target_years == len(years)].sum() / area_w.sum())
            rows.append(row)
    frame = pd.DataFrame(rows)
    frame['annual_metric_definition'] = (
        'accepted national annual table: area-weighted cell rate, then equal-year mean')
    frame['pooled_metric_definition'] = (
        'area-summed numerator divided by area-summed denominator across years')
    return frame


def coverage_table(grid, area_w, years):
    rows = []
    total_area = area_w.sum()
    for (target, threshold), subset in grid.groupby(
            ['utci_target_c', 'temperature_threshold_c'], sort=True):
        subset = subset.sort_values('domain_cell')
        target_years = subset['defined_years_miss_fraction'].to_numpy()
        fpr_years = subset['defined_years_false_positive_rate'].to_numpy()
        rows.append(dict(
            utci_target_c=float(target), temperature_threshold_c=float(threshold),
            n_cells=len(subset), support_area_m2=float(total_area),
            area_share_target_none=float(area_w[target_years == 0].sum() / total_area),
            area_share_target_any_year=float(area_w[target_years > 0].sum() / total_area),
            area_share_target_all_years=float(area_w[target_years == len(years)].sum() / total_area),
            area_share_target_defined_any=float(area_w[target_years > 0].sum() / total_area),
            area_share_target_defined_all=float(area_w[target_years == len(years)].sum() / total_area),
            area_share_nontarget_defined_any=float(area_w[fpr_years > 0].sum() / total_area),
            area_share_nontarget_defined_all=float(area_w[fpr_years == len(years)].sum() / total_area),
            n_cells_target_any=int(np.count_nonzero(target_years > 0)),
            n_cells_target_all=int(np.count_nonzero(target_years == len(years))),
            n_cells_nontarget_any=int(np.count_nonzero(fpr_years > 0)),
            n_cells_nontarget_all=int(np.count_nonzero(fpr_years == len(years))),
            area_weighted_mean_target_defined_years=float(
                np.average(target_years, weights=area_w))))
    return pd.DataFrame(rows)


def quantile_table(grid, area_w, years):
    rows = []
    probabilities = np.array([0.10, 0.25, 0.50, 0.75, 0.90])
    for (target, threshold), subset in grid.groupby(
            ['utci_target_c', 'temperature_threshold_c'], sort=True):
        subset = subset.sort_values('domain_cell')
        for metric in ('miss_fraction', 'false_positive_rate'):
            coverage_column = 'defined_years_' + metric
            defined = subset[coverage_column].to_numpy()
            for rate_definition, column in (
                    ('annual_mean', 'annual_mean_' + metric),
                    ('pooled', 'pooled_' + metric)):
                for coverage_name, mask in (
                        ('defined_any_year', defined > 0),
                        ('defined_all_years', defined == len(years))):
                    values = subset.loc[mask, column].to_numpy(dtype=float)
                    weights = area_w[mask]
                    good = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
                    values, weights = values[good], weights[good]
                    quantiles = (r1.weighted_quantile(values, weights, probabilities)
                                 if len(values) else np.full(len(probabilities), np.nan))
                    row = dict(
                        utci_target_c=float(target), temperature_threshold_c=float(threshold),
                        metric=metric, rate_definition=rate_definition,
                        coverage_set=coverage_name, n_cells=int(len(values)),
                        area_m2=float(weights.sum()),
                        area_share=float(weights.sum() / area_w.sum()),
                        weighted_mean=float(np.average(values, weights=weights))
                        if len(values) else np.nan)
                    for probability, value in zip(probabilities, quantiles):
                        row[f'p{int(probability * 100)}'] = float(value)
                    rows.append(row)
    frame = pd.DataFrame(rows)
    frame['primary_rate_definition'] = frame['rate_definition'] == 'annual_mean'
    return frame


def city_tables(city, eligibility, years):
    require(len(city) == len(eligibility) * 9, 'City table is incomplete')
    city = city.copy()
    city['code'] = city['code'].astype(str)
    main = city[(city['utci_target_c'] == PRIMARY[0])
                & (city['temperature_threshold_c'] == PRIMARY[1])].copy()
    main = main.sort_values('code')
    main_columns = ['code', 'name', 'province', 'common_administrative_fraction',
                    'utci_target_c', 'temperature_threshold_c']
    for metric in r1.METRICS:
        main_columns += ['annual_mean_' + metric, 'defined_years_' + metric]
    main = main[main_columns]

    ranking_rows = []
    for (target, threshold), subset in city.groupby(
            ['utci_target_c', 'temperature_threshold_c'], sort=True):
        for metric in r1.METRICS:
            values = subset['annual_mean_' + metric]
            ranks = values.rank(method='min', ascending=False, na_option='keep')
            for (_, row), rank in zip(subset.iterrows(), ranks):
                ranking_rows.append(dict(
                    code=str(row['code']), name=row['name'], province=row['province'],
                    utci_target_c=float(target), temperature_threshold_c=float(threshold),
                    metric=metric, value=jsonable(row['annual_mean_' + metric]),
                    defined_years=int(row['defined_years_' + metric]),
                    rank_desc=None if pd.isna(rank) else int(rank),
                    n_ranked=int(values.notna().sum()),
                    n_cities_total=len(subset), n_missing=int(values.isna().sum())))
    ranking = pd.DataFrame(ranking_rows)
    ranking['_rank_sort'] = pd.to_numeric(ranking['rank_desc'], errors='coerce')
    ranking = ranking.sort_values(
        ['utci_target_c', 'temperature_threshold_c', 'metric', '_rank_sort'],
        na_position='last').drop(columns='_rank_sort')
    ranking['rank_desc'] = ranking['rank_desc'].astype('Int64')

    primary = city[(city['utci_target_c'] == PRIMARY[0])
                   & (city['temperature_threshold_c'] == PRIMARY[1])].copy()
    wide = primary[['code', 'name', 'province']].copy()
    for metric in r1.METRICS:
        wide[metric] = primary['annual_mean_' + metric].to_numpy()
        wide['rank_' + metric] = primary['annual_mean_' + metric].rank(
            method='min', ascending=False, na_option='keep').to_numpy()
    wide = wide.sort_values('code')

    distribution_rows = []
    for (target, threshold), subset in city.groupby(
            ['utci_target_c', 'temperature_threshold_c'], sort=True):
        for metric in r1.METRICS:
            for province, group in subset.groupby('province', sort=True):
                values = group['annual_mean_' + metric].dropna().to_numpy(dtype=float)
                row = dict(utci_target_c=float(target), temperature_threshold_c=float(threshold),
                           metric=metric, province=province, n_cities=len(group),
                           n_defined=len(values), statistic_unit='city',
                           weighting='unweighted_across_cities',
                           province_area_rate=False)
                if len(values):
                    row.update(mean=float(values.mean()), median=float(np.median(values)),
                               minimum=float(values.min()), maximum=float(values.max()),
                               p10=float(np.quantile(values, 0.10)),
                               p25=float(np.quantile(values, 0.25)),
                               p75=float(np.quantile(values, 0.75)),
                               p90=float(np.quantile(values, 0.90)))
                else:
                    row.update(mean=None, median=None, minimum=None, maximum=None,
                               p10=None, p25=None, p75=None, p90=None)
                distribution_rows.append(row)
    distribution = pd.DataFrame(distribution_rows)

    definition_rows = []
    defined_columns = ['defined_years_' + metric for metric in r1.METRICS]
    for (target, threshold), subset in city.groupby(
            ['utci_target_c', 'temperature_threshold_c'], sort=True):
        row = dict(utci_target_c=float(target), temperature_threshold_c=float(threshold),
                   n_cities_total=len(subset),
                   n_all_six_metrics_defined_all_years=int(
                       (subset[defined_columns] == len(years)).all(axis=1).sum()))
        for metric in r1.METRICS:
            row['n_' + metric + '_defined_all_years'] = int(
                (subset['defined_years_' + metric] == len(years)).sum())
            row['n_' + metric + '_defined_any_year'] = int(
                (subset['defined_years_' + metric] > 0).sum())
        definition_rows.append(row)
    definitions = pd.DataFrame(definition_rows)
    return main, ranking, wide, distribution, definitions


def band_table(counts, valid, area_w, band_ids, labels, lower, upper,
               band_type, cfg):
    targets = cfg['utci_targets_c']
    thresholds = cfg['temperature_thresholds_c']
    total_area = area_w.sum()
    rows = []
    for band in np.unique(band_ids):
        mask = band_ids == band
        cells = area_w[mask]
        sub_counts = counts[:, :, :, mask, :].astype(float)
        sub_valid = valid[:, mask].astype(float)
        require(np.all(sub_valid > 0), 'Band contains non-positive valid hours')


        cell_shares = sub_counts / sub_valid[:, None, None, :, None]
        aggregated_shares = (np.tensordot(cell_shares, cells, axes=([3], [0]))
                             / cells.sum())


        count_totals = np.tensordot(sub_counts, cells, axes=([3], [0]))
        count_valid = np.tensordot(sub_valid, cells, axes=([1], [0]))
        label = labels[mask][0]
        low, high = float(lower[mask][0]), float(upper[mask][0])
        for i, target in enumerate(targets):
            for j, threshold in enumerate(thresholds):
                H, L, F, C = (aggregated_shares[:, i, j, k] for k in range(4))
                heat = H + L
                missed = L
                false = F
                disagreement = L + F
                miss_fraction = np.divide(L, H + L, out=np.full_like(L, np.nan),
                                          where=(H + L) > 0)
                fpr = np.divide(F, F + C, out=np.full_like(F, np.nan),
                                where=(F + C) > 0)
                rawH, rawL, rawF, rawC = (count_totals[:, i, j, k] for k in range(4))
                row = dict(
                    band_type=band_type, band_label=label,
                    band_lower_deg=low, band_upper_deg=high,
                    n_cells=int(mask.sum()), area_m2=float(cells.sum()),
                    area_share=float(cells.sum() / total_area),
                    utci_target_c=float(target),
                    temperature_threshold_c=float(threshold),
                    annual_definition='area-weighted cell shares per year, then ratio; equal-year mean',
                    count_pooled_definition='area-summed raw counts; auxiliary only')
                for metric, values in (
                        ('heat_share', heat), ('missed_share', missed),
                        ('false_share', false), ('disagreement_all_hours', disagreement),
                        ('miss_fraction', miss_fraction),
                        ('false_positive_rate', fpr)):
                    mean, defined = mean_defined(values, axis=0)
                    row['annual_mean_' + metric] = float(mean)
                    row['defined_years_' + metric] = int(defined)
                row['count_pooled_heat_share'] = float(
                    (rawH.sum() + rawL.sum()) / count_valid.sum())
                row['count_pooled_missed_share'] = float(rawL.sum() / count_valid.sum())
                row['count_pooled_false_share'] = float(rawF.sum() / count_valid.sum())
                row['count_pooled_disagreement_all_hours'] = float(
                    (rawL.sum() + rawF.sum()) / count_valid.sum())
                row['count_pooled_miss_fraction'] = (
                    float(rawL.sum() / (rawH.sum() + rawL.sum()))
                    if rawH.sum() + rawL.sum() > 0 else np.nan)
                row['count_pooled_false_positive_rate'] = (
                    float(rawF.sum() / (rawF.sum() + rawC.sum()))
                    if rawF.sum() + rawC.sum() > 0 else np.nan)
                rows.append(row)
    return pd.DataFrame(rows)


def heat_bin_table(counts, valid, grid, area_w, cfg):
    targets = cfg['utci_targets_c']
    thresholds = cfg['temperature_thresholds_c']
    total_area = area_w.sum()
    rows = []
    for (target, threshold), subset in grid.groupby(
            ['utci_target_c', 'temperature_threshold_c'], sort=True):
        i = targets.index(float(target))
        j = thresholds.index(float(threshold))
        subset = subset.sort_values('domain_cell').reset_index(drop=True)
        heat = subset['annual_mean_heat_share'].to_numpy(dtype=float)
        bins = r1.heat_share_bin(heat)
        for bin_id in range(len(r1.HEAT_BIN_LABELS)):
            mask = bins == bin_id
            if not mask.any():
                continue
            cells = area_w[mask]
            defined = mask & (subset['defined_years_miss_fraction'].to_numpy() > 0)
            values = subset['annual_mean_miss_fraction'].to_numpy(dtype=float)
            occupancy = subset['annual_mean_missed_share'].to_numpy(dtype=float)
            cond_values = values[defined]
            cond_weights = area_w[defined]
            good = np.isfinite(cond_values) & (cond_weights > 0)
            selected = np.flatnonzero(defined)
            H = counts[:, i, j, selected, 0].astype(float)
            L = counts[:, i, j, selected, 1].astype(float)
            V = valid[:, selected].astype(float)
            target_hours = H + L
            H_all = counts[:, i, j, mask, 0].astype(float)
            L_all = counts[:, i, j, mask, 1].astype(float)
            F_all = counts[:, i, j, mask, 2].astype(float)
            C_all = counts[:, i, j, mask, 3].astype(float)
            V_all = valid[:, mask].astype(float)
            target_hours_all = H_all + L_all
            nontarget_hours_all = F_all + C_all
            row = dict(
                utci_target_c=float(target), temperature_threshold_c=float(threshold),
                heat_share_bin=r1.HEAT_BIN_LABELS[bin_id], heat_share_bin_id=bin_id,
                bin_definition='fixed edges 0, (0,0.01%], (0.01%,0.1%], (0.1%,1%], (1%,5%], >5%',
                n_cells=int(mask.sum()), area_m2=float(cells.sum()),
                area_share_of_support=float(cells.sum() / total_area),
                n_cells_target_defined=int(defined.sum()),
                area_m2_target_defined=float(area_w[defined].sum()),
                area_share_target_defined_within_bin=float(
                    area_w[defined].sum() / cells.sum()) if cells.sum() > 0 else np.nan,
                area_share_target_defined_of_support=float(
                    area_w[defined].sum() / total_area),
                mean_heat_share=float(np.average(heat[mask], weights=cells)),
                annual_mean_miss_fraction_defined=float(
                    np.average(cond_values[good], weights=cond_weights[good]))
                if good.any() else np.nan,
                pooled_miss_fraction_defined=float(
                    r1.area_ratio(L.sum(0), target_hours.sum(0), area_w[selected]))
                if defined.any() else np.nan,
                annual_mean_missed_share=float(np.average(occupancy[mask], weights=cells)),
                pooled_missed_share=float(
                    r1.area_ratio(L_all.sum(0), V_all.sum(0), area_w[mask])),
                pooled_false_share=float(
                    r1.area_ratio(F_all.sum(0), V_all.sum(0), area_w[mask])),
                pooled_false_positive_rate=float(
                    r1.area_ratio(F_all.sum(0), nontarget_hours_all.sum(0),
                                  area_w[mask])),
                valid_area_hours=float(np.sum(area_w[mask] * V_all.sum(0))),
                target_area_hours=float(np.sum(area_w[mask] * target_hours_all.sum(0))),
                nontarget_area_hours=float(
                    np.sum(area_w[mask] * nontarget_hours_all.sum(0))),
                denominator_note='area_m2 is fixed support area; *_area_hours are area-weighted hours')
            rows.append(row)
    return pd.DataFrame(rows)


def correlation_table(grid, city, area_w):
    pairs = (('heat_share', 'miss_fraction'), ('heat_share', 'disagreement_all_hours'),
             ('heat_share', 'missed_share'), ('heat_share', 'false_share'))
    rows = []
    for level, frame, weights in (('grid', grid, area_w), ('city', city, None)):
        for (target, threshold), subset in frame.groupby(
                ['utci_target_c', 'temperature_threshold_c'], sort=True):
            if level == 'grid':
                subset = subset.sort_values('domain_cell')
            for x_metric, y_metric in pairs:
                x = subset['annual_mean_' + x_metric].to_numpy(dtype=float)
                y = subset['annual_mean_' + y_metric].to_numpy(dtype=float)
                if weights is None:
                    weight = None
                    n = int(np.count_nonzero(np.isfinite(x) & np.isfinite(y)))
                    row_weighting = 'unweighted_across_cities'
                else:
                    require(len(weights) == len(subset), 'Grid weights are not aligned')
                    weight = weights
                    good = np.isfinite(x) & np.isfinite(y) & (weight > 0)
                    n = int(good.sum())
                    row_weighting = 'fixed_support_area'
                rows.append(dict(
                    level=level, utci_target_c=float(target),
                    temperature_threshold_c=float(threshold),
                    x_metric=x_metric, y_metric=y_metric, n=n,
                    n_total=len(subset), weighting=row_weighting,
                    pearson=r1.weighted_corr(x, y, weight),
                    spearman=r1.weighted_rank_corr(x, y, weight),
                    slope_y_per_unit_x=r1.weighted_slope(x, y, weight),
                    inference='descriptive only; no p-value or confidence interval'))
    return pd.DataFrame(rows)


def covariance_table(counts, valid, grid, area_w, years, cfg):
    targets = cfg['utci_targets_c']
    thresholds = cfg['temperature_thresholds_c']
    rows = []
    for (target, threshold), subset in grid.groupby(
            ['utci_target_c', 'temperature_threshold_c'], sort=True):
        i = targets.index(float(target))
        j = thresholds.index(float(threshold))
        subset = subset.sort_values('domain_cell')
        defined = subset['defined_years_miss_fraction'].to_numpy() == len(years)
        if not defined.any():
            continue
        selected = np.flatnonzero(defined)
        H = counts[:, i, j, selected, 0].astype(float)
        L = counts[:, i, j, selected, 1].astype(float)
        F = counts[:, i, j, selected, 2].astype(float)
        V = valid[:, selected].astype(float)
        cells = area_w[selected]
        heat = (H + L) / V
        miss = L / (H + L)
        false = F / V
        disagreement = (L + F) / V
        mean_heat = heat.mean(axis=0)
        mean_miss = miss.mean(axis=0)
        mean_product = (heat * miss).mean(axis=0)
        time_covariance = mean_product - mean_heat * mean_miss
        mean_heat_area = float(np.average(mean_heat, weights=cells))
        mean_miss_area = float(np.average(mean_miss, weights=cells))
        product_of_means = mean_heat_area * mean_miss_area
        area_covariance = float(np.average(mean_heat * mean_miss, weights=cells)
                                ) - product_of_means
        within_cell_time_covariance = float(np.average(time_covariance, weights=cells))
        mean_product_area = float(np.average(mean_product, weights=cells))
        mean_false_area = float(np.average(false.mean(axis=0), weights=cells))
        mean_disagreement_area = float(np.average(disagreement.mean(axis=0), weights=cells))
        rows.append(dict(
            utci_target_c=float(target), temperature_threshold_c=float(threshold),
            included_cells=int(len(selected)),
            included_area_share=float(cells.sum() / area_w.sum()),
            mean_heat_share=mean_heat_area,
            mean_miss_fraction=mean_miss_area,
            product_of_area_means=product_of_means,
            area_mean_of_cell_mean_products=mean_product_area,
            area_covariance_of_cell_means=area_covariance,
            area_mean_within_cell_time_covariance=within_cell_time_covariance,
            decomposition_residual=abs(product_of_means + area_covariance
                                       + within_cell_time_covariance - mean_product_area),
            mean_false_share=mean_false_area,
            mean_disagreement_share=mean_disagreement_area,
            disagreement_identity_residual=abs(mean_product_area + mean_false_area
                                               - mean_disagreement_area),
            identity='missed_share=heat_share*miss_fraction per cell-year; '
                     'cross-year product mean is not the product of means'))
    return pd.DataFrame(rows)


def make_figures(grid, city, run, directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figures = {}
    subset = grid[(grid['utci_target_c'] == PRIMARY[0])
                  & (grid['temperature_threshold_c'] == PRIMARY[1])]
    mask = np.isfinite(subset['annual_mean_miss_fraction'].to_numpy())
    x = subset['annual_mean_heat_share'].to_numpy()[mask] * 100
    y = subset['annual_mean_miss_fraction'].to_numpy()[mask] * 100
    weights = subset['fixed_union_area_m2'].to_numpy()[mask]
    fig, axis = plt.subplots(figsize=(6.4, 4.8))
    axis.scatter(x, y, s=7, alpha=0.18, color='#2b6cb0', edgecolors='none')
    axis.set_xlabel('Annual mean heat-stress share (%)')
    axis.set_ylabel('Annual mean miss fraction (%)')
    axis.set_title('Fixed grid cells, UTCI 35 / air 35')
    axis.text(0.02, 0.98,
              f'n={int(mask.sum())} defined cells\n'
              f'weighted Pearson={r1.weighted_corr(x, y, weights):.3f}\n'
              f'weighted Spearman={r1.weighted_rank_corr(x, y, weights):.3f}',
              transform=axis.transAxes, va='top', fontsize=8)
    fig.tight_layout()
    path = directory / 'grid_heat_vs_miss.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    figures['grid_heat_vs_miss'] = path
    run.output(path)

    subset = city[(city['utci_target_c'] == PRIMARY[0])
                  & (city['temperature_threshold_c'] == PRIMARY[1])]
    x = subset['annual_mean_heat_share'].to_numpy() * 100
    y = subset['annual_mean_disagreement_all_hours'].to_numpy() * 100
    fig, axis = plt.subplots(figsize=(6.4, 4.8))
    axis.scatter(x, y, s=16, alpha=0.65, color='#c05621', edgecolors='none')
    axis.set_xlabel('City annual mean heat-stress share (%)')
    axis.set_ylabel('City annual mean disagreement share (%)')
    axis.set_title('357 cities, UTCI 35 / air 35')
    axis.text(0.02, 0.98,
              f'n={len(subset)} cities\n'
              f'Pearson={r1.weighted_corr(x, y):.3f}\n'
              f'Spearman={r1.weighted_rank_corr(x, y):.3f}',
              transform=axis.transAxes, va='top', fontsize=8)
    fig.tight_layout()
    path = directory / 'city_heat_vs_disagreement.png'
    fig.savefig(path, dpi=180)
    plt.close(fig)
    figures['city_heat_vs_disagreement'] = path
    run.output(path)
    return figures


def distribution_summary(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(n=0)
    return dict(n=int(len(values)), mean=float(values.mean()),
                median=float(np.median(values)),
                p10=float(np.quantile(values, 0.10)),
                p25=float(np.quantile(values, 0.25)),
                p75=float(np.quantile(values, 0.75)),
                p90=float(np.quantile(values, 0.90)),
                minimum=float(values.min()), maximum=float(values.max()))


def city_range(subset, metric):
    values = subset['annual_mean_' + metric]
    good = values.notna()
    if not good.any():
        return None
    minimum = subset.loc[values == values[good].min()].iloc[0]
    maximum = subset.loc[values == values[good].max()].iloc[0]
    return dict(
        minimum=dict(code=str(minimum['code']), name=minimum['name'],
                     province=minimum['province'], value=float(minimum['annual_mean_' + metric])),
        maximum=dict(code=str(maximum['code']), name=maximum['name'],
                     province=str(maximum['province']), value=float(maximum['annual_mean_' + metric])))


def main():
    cfg = read_config()
    run = Run('results1_spatial_baseline', cfg)
    try:
        global SUMMARY_REPORT, SUMMARY_AUDIT, TREND_REPORT, TREND_AUDIT
        global EVALUATION_ACCEPTANCE, SOURCE_QUALITY, GRID_TABLE, CITY_TABLE, ANNUAL_TABLE
        SUMMARY_REPORT = load_generated('results/results1/spatial_current.json', cfg, run)
        SUMMARY_AUDIT = load_generated('results/results1/spatial_acceptance_current.json', cfg, run)
        TREND_REPORT = load_generated('data/processed/trends_candidate_current.json', cfg, run)
        TREND_AUDIT = load_generated('data/processed/trends_acceptance_current.json', cfg, run)
        EVALUATION_ACCEPTANCE = load_generated('data/processed/evaluation_acceptance_current.json', cfg, run)
        SOURCE_QUALITY = load_generated('data/processed/source_version_acceptance_current.json', cfg, run)
        spatial = json.loads(SUMMARY_REPORT.read_text(encoding='utf-8'))
        GRID_TABLE, CITY_TABLE = Path(spatial['grid_table']), Path(spatial['city_table'])
        ANNUAL_TABLE = Path(json.loads(TREND_REPORT.read_text(encoding='utf-8'))['annual_table'])
        loaded = load_verified_inputs(cfg, run)
        summary = loaded['summary']
        evidence = loaded['evidence']
        years = list(range(cfg['start_year'], cfg['end_year'] + 1))
        targets = cfg['utci_targets_c']
        thresholds = cfg['temperature_thresholds_c']

        with np.load(loaded['support']['arrays']) as handle:
            selected, area, flat = handle['selected'], handle['area_m2'], handle['flat_indices']
        with np.load(loaded['spatial']['arrays']) as handle:
            latitude, longitude = handle['latitude'], handle['longitude']
            require(np.array_equal(handle['flat_indices'], flat),
                    'Spatial weights and fixed support grids differ')
        cell_indices = np.flatnonzero(selected)
        area_w = area[cell_indices]
        require(np.all(area_w > 0), 'Fixed support contains non-positive area')
        y_index, x_index = np.divmod(flat[cell_indices], len(longitude))
        cell_lat = latitude[y_index]
        cell_lon = longitude[x_index]
        lat_lower, lat_upper, lat_labels = r1.fixed_band(cell_lat, 5.0, 'N', 'S')
        lon_lower, lon_upper, lon_labels = r1.fixed_band(cell_lon, 10.0, 'E', 'W')

        grid = pd.read_csv(GRID_TABLE)
        city = pd.read_csv(CITY_TABLE, dtype={'code': str})
        annual = pd.read_csv(ANNUAL_TABLE, dtype={'code': str})
        eligibility = pd.read_csv(loaded['support']['cities'], dtype={'city_code': str})
        eligibility = eligibility[eligibility['eligible']]
        require(len(eligibility) == summary['eligible_cities'],
                'Eligible city count differs from accepted support')
        require(len(grid) == len(cell_indices) * len(targets) * len(thresholds),
                'Grid table does not match fixed support size')

        counts, valid = load_counts(summary, cfg, cell_indices)
        verification = verify_against_accepted_tables(
            counts, valid, area_w, grid, annual, cfg, years, cell_indices)

        national = national_table(counts, valid, area_w, grid, annual, cfg, years)
        coverage = coverage_table(grid, area_w, years)
        quantiles = quantile_table(grid, area_w, years)
        city_main, city_ranking, city_wide, city_distribution, city_definitions = city_tables(
            city, eligibility, years)
        lat_bands = band_table(counts, valid, area_w, lat_lower.astype(int),
                               lat_labels, lat_lower, lat_upper, 'latitude_5deg', cfg)
        lon_bands = band_table(counts, valid, area_w, lon_lower.astype(int),
                               lon_labels, lon_lower, lon_upper, 'longitude_10deg', cfg)
        heat_bins = heat_bin_table(counts, valid, grid, area_w, cfg)
        correlations = correlation_table(grid, city, area_w)
        covariance = covariance_table(counts, valid, grid, area_w, years, cfg)

        primary_grid = grid[(grid['utci_target_c'] == PRIMARY[0])
                            & (grid['temperature_threshold_c'] == PRIMARY[1])].copy()
        primary_grid['latitude_band'] = lat_labels
        primary_grid['longitude_band'] = lon_labels
        primary_grid['heat_share_bin'] = [r1.HEAT_BIN_LABELS[value]
                                          for value in r1.heat_share_bin(
                                              primary_grid['annual_mean_heat_share'].to_numpy())]
        grid_columns = ['utci_target_c', 'temperature_threshold_c', 'domain_cell',
                        'flat_index', 'latitude', 'longitude', 'latitude_band',
                        'longitude_band', 'heat_share_bin', 'fixed_union_area_m2']
        for metric in r1.METRICS:
            grid_columns += ['annual_mean_' + metric, 'defined_years_' + metric]
        grid_columns += ['pooled_miss_fraction', 'pooled_false_positive_rate',
                         'valid_hours', 'hit_hours', 'missed_hours', 'false_hours',
                         'correct_hours', 'target_hours']
        primary_grid = primary_grid[grid_columns].sort_values('domain_cell')

        require(abs(lat_bands.groupby(['utci_target_c', 'temperature_threshold_c'])
                    ['area_share'].sum().sub(1.0).max()) < 1e-12,
                'Latitude band area shares do not sum to one')
        require(abs(lon_bands.groupby(['utci_target_c', 'temperature_threshold_c'])
                    ['area_share'].sum().sub(1.0).max()) < 1e-12,
                'Longitude band area shares do not sum to one')
        require(abs(heat_bins.groupby(['utci_target_c', 'temperature_threshold_c'])
                    ['area_share_of_support'].sum().sub(1.0).max()) < 1e-12,
                'Heat-share bin area shares do not sum to one')

        primary_national = national[(national['utci_target_c'] == PRIMARY[0])
                                    & (national['temperature_threshold_c'] == PRIMARY[1])].iloc[0]
        national_series = annual[(annual['geography'] == 'national')
                                 & (annual['utci_target_c'] == PRIMARY[0])
                                 & (annual['temperature_threshold_c'] == PRIMARY[1])]
        national_series = national_series.sort_values('year')[
            ['year'] + list(r1.METRICS)].copy()

        primary_coverage = coverage[(coverage['utci_target_c'] == PRIMARY[0])
                                    & (coverage['temperature_threshold_c'] == PRIMARY[1])].iloc[0]
        primary_quantiles = quantiles[(quantiles['utci_target_c'] == PRIMARY[0])
                                      & (quantiles['temperature_threshold_c'] == PRIMARY[1])]
        primary_city = city[(city['utci_target_c'] == PRIMARY[0])
                            & (city['temperature_threshold_c'] == PRIMARY[1])]
        primary_city_main = city_main
        primary_distribution = city_distribution[
            (city_distribution['utci_target_c'] == PRIMARY[0])
            & (city_distribution['temperature_threshold_c'] == PRIMARY[1])]
        primary_definitions = city_definitions[
            (city_definitions['utci_target_c'] == PRIMARY[0])
            & (city_definitions['temperature_threshold_c'] == PRIMARY[1])].iloc[0]
        primary_lat = lat_bands[(lat_bands['utci_target_c'] == PRIMARY[0])
                                & (lat_bands['temperature_threshold_c'] == PRIMARY[1])]
        primary_lon = lon_bands[(lon_bands['utci_target_c'] == PRIMARY[0])
                                & (lon_bands['temperature_threshold_c'] == PRIMARY[1])]
        primary_bins = heat_bins[(heat_bins['utci_target_c'] == PRIMARY[0])
                                 & (heat_bins['temperature_threshold_c'] == PRIMARY[1])]
        primary_corr = correlations[(correlations['utci_target_c'] == PRIMARY[0])
                                    & (correlations['temperature_threshold_c'] == PRIMARY[1])]
        primary_cov = covariance[(covariance['utci_target_c'] == PRIMARY[0])
                                 & (covariance['temperature_threshold_c'] == PRIMARY[1])]

        heat = primary_grid['annual_mean_heat_share'].to_numpy(dtype=float)
        miss = primary_grid['annual_mean_miss_fraction'].to_numpy(dtype=float)
        good = np.isfinite(heat) & np.isfinite(miss)
        identity_error = 0.0
        for y, year in enumerate(years):
            H = counts[y, targets.index(PRIMARY[0]), thresholds.index(PRIMARY[1]), :, 0].astype(float)
            L = counts[y, targets.index(PRIMARY[0]), thresholds.index(PRIMARY[1]), :, 1].astype(float)
            V = valid[y].astype(float)
            heat_y = (H + L) / V
            miss_y = np.divide(L, H + L, out=np.full_like(L, np.nan),
                               where=(H + L) > 0)
            missed_y = L / V
            valid_pair = np.isfinite(miss_y)
            identity_error = max(identity_error, float(np.max(np.abs(
                missed_y[valid_pair] - heat_y[valid_pair] * miss_y[valid_pair]))))
        verification['max_abs_identity_missed_equals_heat_times_miss'] = identity_error
        verification['latitude_band_area_share_sum'] = float(
            primary_lat['area_share'].sum())
        verification['longitude_band_area_share_sum'] = float(
            primary_lon['area_share'].sum())
        verification['heat_share_bin_area_share_sum'] = float(
            primary_bins['area_share_of_support'].sum())
        verification['national_35_35_annual_mean'] = {
            metric: float(primary_national['annual_mean_' + metric]) for metric in r1.METRICS}
        verification['city_count'] = int(len(primary_city))
        verification['all_checks_passed'] = True

        output = ROOT / 'results/results1' / run.id
        tables = output / 'tables'
        figures_dir = output / 'figures'
        tables.mkdir(parents=True)
        figures_dir.mkdir(parents=True)

        table_frames = {
            'national_9_combinations': (national, tables / 'national_9_combinations.csv'),
            'national_annual_series_35_35': (national_series, tables / 'national_annual_series_35_35.csv'),
            'grid_event_coverage_9_combinations': (coverage, tables / 'grid_event_coverage_9_combinations.csv'),
            'grid_conditional_quantiles_9_combinations': (quantiles, tables / 'grid_conditional_quantiles_9_combinations.csv'),
            'grid_main_35_35': (primary_grid, tables / 'grid_main_35_35.csv'),
            'city_main_35_35': (city_main, tables / 'city_main_35_35.csv'),
            'city_rankings_9_combinations': (city_ranking, tables / 'city_rankings_9_combinations.csv'),
            'city_rankings_35_35': (city_wide, tables / 'city_rankings_35_35.csv'),
            'city_province_distribution_9_combinations': (city_distribution, tables / 'city_province_distribution_9_combinations.csv'),
            'city_common_definition_9_combinations': (city_definitions, tables / 'city_common_definition_9_combinations.csv'),
            'bands_latitude_9_combinations': (lat_bands, tables / 'bands_latitude_9_combinations.csv'),
            'bands_longitude_9_combinations': (lon_bands, tables / 'bands_longitude_9_combinations.csv'),
            'heat_share_bins_9_combinations': (heat_bins, tables / 'heat_share_bins_9_combinations.csv'),
            'correlations_9_combinations': (correlations, tables / 'correlations_9_combinations.csv'),
            'covariance_decomposition_9_combinations': (covariance, tables / 'covariance_decomposition_9_combinations.csv'),
        }
        table_paths = {}
        for key, (frame, path) in table_frames.items():
            write_csv(frame, path)
            run.output(path)
            table_paths[key] = path

        figure_paths = make_figures(grid, city, run, figures_dir)
        for path in figure_paths.values():
            run.output(path)

        summary_payload = dict(
            status='exploratory_results1_spatial_baseline_pending_codex_review',
            run_id=run.id,
            scope='Results1 part 1 only: spatial baseline; no trend, mechanism, '
                  'population, manuscript or inferential analysis',
            study_id=cfg['study_id'],
            config_sha256=cfg['_sha256'],
            years=years,
            primary_combination=dict(utci_target_c=PRIMARY[0],
                                     temperature_threshold_c=PRIMARY[1]),
            definitions=dict(
                annual_mean='arithmetic mean of annual rates over the 20 study years',
                national_annual='accepted national rows: area-weighted cell rate per year, then equal-year mean',
                pooled='area-summed numerator divided by area-summed denominator across years',
                grid_conditional_quantile='area-weighted empirical quantile over fixed-support cells',
                bands='fixed 5-degree latitude and 10-degree longitude bands; cell-centroid assignment; area-weighted cell shares per year then ratio, equal-year mean; count-pooled values are auxiliary',
                city='administrative-area average per city; unweighted across cities in province tables',
                inference='descriptive only; no p-values, confidence intervals or significance'),
            inputs=evidence,
            verification=verification,
            national_9_combinations=records(national),
            grid_event_coverage_9_combinations=records(coverage),
            grid_conditional_quantiles_9_combinations=records(quantiles),
            primary_35_35=dict(
                national=dict(records(primary_national.to_frame().T)[0]),
                national_annual_series=records(national_series),
                grid_event_coverage=dict(records(primary_coverage.to_frame().T)[0]),
                grid_conditional_quantiles=records(primary_quantiles),
                grid_conditional_distribution=dict(
                    weighting='unweighted_across_defined_cells',
                    n_defined_cells=int(good.sum()),
                    heat_share=distribution_summary(heat),
                    miss_fraction=distribution_summary(miss)),
                city=dict(
                    n_cities=int(len(primary_city)),
                    n_all_six_metrics_defined_all_years=int(
                        primary_definitions['n_all_six_metrics_defined_all_years']),
                    metric_defined_counts=dict(records(
                        primary_definitions.to_frame().T)[0]),
                    distribution_weighting='unweighted_across_cities',
                    distribution=dict({metric: distribution_summary(
                        primary_city['annual_mean_' + metric]) for metric in r1.METRICS}),
                    range=dict({metric: city_range(primary_city, metric)
                                for metric in r1.METRICS})),
                province_city_distribution=records(primary_distribution),
                latitude_bands=records(primary_lat),
                longitude_bands=records(primary_lon),
                heat_share_bins=records(primary_bins),
                correlations=records(primary_corr),
                covariance_decomposition=records(primary_cov)),
            tables={key: str(path) for key, path in table_paths.items()},
            figures={key: str(path) for key, path in figure_paths.items()},
            limitations=[
                'Descriptive spatial baseline only; no inference, significance, p-values or confidence intervals.',
                'Latitude and longitude bands are fixed geometric strata, not natural, climatic or administrative regions.',
                'City values are averages over administrative areas, not urban-core microclimate; province tables describe unweighted city distributions and are not province area totals or province-level rates.',
                'Conditional rates are undefined when the denominator is zero; the two coverage sets (defined at least once and defined in all 20 years) are reported separately.',
                'National annual conditional rates follow the accepted annual table; pooled rates are shown separately and can differ in level by construction.',
                'Heat share and disagreement are algebraically linked through missed_share=heat_share*miss_fraction; their correlation is not an independent mechanism.',
                'Bands and bins are descriptive summaries; no spatial continuity or regional significance is claimed.',
                'Source measurements are not revalidated here; accepted audits and hashes are the input gate.'],
            not_done=[
                'No formal maps, basemaps or geographic continuity surface.',
                'No trend, mechanism, population-exposure or health-outcome analysis.',
                'No province area-level rate; only city-level distributions by province.',
                'No manuscript text, figure layout or interpretation of results.'])
        summary_path = output / 'summary.json'
        write_json(summary_path, jsonable(summary_payload))
        run.output(summary_path)

        readme = output / 'README_ANALYSIS.md'
        readme.write_text(README_TEXT.format(GRID_TABLE=GRID_TABLE, SUMMARY_AUDIT=SUMMARY_AUDIT, ANNUAL_TABLE=ANNUAL_TABLE, TREND_AUDIT=TREND_AUDIT), encoding='utf-8')
        run.output(readme)

        run.finish()
        print(str(summary_path), flush=True)
    except BaseException as error:
        run.finish(error)
        raise


README_TEXT = """# Results1 第一部分：空间基线口径与产物

本目录只包含识别偏差第一部分的空间基线描述结果。输入全部来自已验收的固定共同支持、九组年度分类计数和年度汇总表；没有运行趋势、机制、人口、地图或论文写作分析。

## 输入和验收

- 空间表：{GRID_TABLE.parent}，其哈希与独立审计 {SUMMARY_AUDIT} 的候选哈希一致。
- 年度指标：{ANNUAL_TABLE}，对应年度趋势审计 {TREND_AUDIT} 已通过。
- 固定支持、空间权重、20 个年度 `evaluation.json` 和 `grid_counts.npz` 的 SHA-256 在脚本运行前逐项核对；任一项不一致即停止。
- 运行使用 `Run`/`ResourceGuard`，数值线程数为 1，最多 2 个逻辑 CPU；来源哈希和代码快照保留在 `runs/<run_id>/`。

## 主要口径

1. **主案例与敏感性**：35/35 为主案例，九组 UTCI×气温阈值全部保留。正文优先使用年度等权多年均值，即先算每年比率，再对 20 年取等权平均。
2. **网格条件率**：`miss_fraction=L/(H+L)`、`false_positive_rate=F/(F+C)`。分母为零时缺失，不作零值填补。
3. **全国年度条件率**：直接取已验收 `annual_metrics.csv` 的 national 行，再对 20 年取等权平均。该口径是逐年对网格比率作固定面积加权，不是对格点条件率作简单平均。
4. **pooled 条件率**：先按固定支持面积汇总分子和分母，再相除；可跨格点、跨年份汇总。它与年度等权均值不是同一个量，分别列出。
5. **事件覆盖**：按固定支持面积计算。`defined_years_miss_fraction` 记录该网格 20 年中目标事件（H+L>0）出现的年数，据此区分“至少一年定义”和“20 年均定义”。
6. **条件率分位数**：固定支持面积加权的经验分位数；分别对 `annual_mean` 与 `pooled` 两种网格比率、以及“至少一年定义”和“20 年均定义”两套覆盖给出。`false_positive_rate` 使用其自身分母定义覆盖。
7. **城市**：城市值是行政面积内固定网格的面积加权平均，不是城市核心区微气候。每省分组统计以城市为单位、跨城市不加面积权重，只描述城市分布，**不是省面积汇总，也不是省级总体率**。排名覆盖全部 357 个城市；某指标缺失的城市保留在长表中但不参与排名。
8. **纬带/经带**：固定 5°纬带、10°经带，按网格质心归属。每带逐年先把每个网格的四类计数除以该网格共同有效小时，再按固定面积加权得到状态份额，最后由加权分子/分母构造条件率；随后对 20 年取等权平均。`count_pooled_*` 是直接汇总原始计数的辅助口径，只作诊断，不作为 `annual_mean_*`。表中同时给出固定支持内的面积份额。经纬带只是描述性几何分层，不是自然分区。
9. **热应激频率区间**：固定边界为 0、(0,0.01%]、(0.01%,0.1%]、(0.1%,1%]、(1%,5%]、(>5%)，按 20 年 `annual_mean_heat_share` 分箱，不按结果调整阈值。表中明示固定支持面积、面积份额、目标事件定义面积份额和面积小时分母。
10. **相关**：网格用固定支持面积加权 Pearson 和加权 Spearman；城市跨城市不加权。只作描述，不计算 p 值、置信区间或独立样本推断。
11. **恒等式**：每个格点每年 `missed_share = heat_share × miss_fraction`；`disagreement_all_hours` 还包含 `false_share`。因此热应激频率与综合有偏率的相关不能解释为独立机制。跨年平均乘积不等于平均的乘积，`covariance_decomposition_9_combinations.csv` 给出面积加权分解及残差。
12. **图件**：仅两张统计检查散点图，轴标签为英文；不是地图，不表示空间连续性。

## 产物

- `summary.json`：主结果数字、输入哈希、核验值、全部表图路径、限制和未做事项。
- `tables/national_9_combinations.csv`：九组全国年度等权均值与 pooled 指标。
- `tables/national_annual_series_35_35.csv`：35/35 全国 20 年年度序列。
- `tables/grid_event_coverage_9_combinations.csv`：固定支持面积事件覆盖。
- `tables/grid_conditional_quantiles_9_combinations.csv`：条件率面积加权分位数（两套覆盖、两种比率定义）。
- `tables/grid_main_35_35.csv`：35/35 固定网格主要列（含纬带、经带和热应激频率区间）。
- `tables/city_main_35_35.csv`：35/35 城市主要列。
- `tables/city_rankings_9_combinations.csv`：九组、六指标、全部 357 城市的完整排名。
- `tables/city_rankings_35_35.csv`：35/35 城市宽表和六项排名。
- `tables/city_province_distribution_9_combinations.csv`：每省城市分布统计（城市单位，非省面积率）。
- `tables/city_common_definition_9_combinations.csv`：城市各指标共同定义年数统计。
- `tables/bands_latitude_9_combinations.csv`、`tables/bands_longitude_9_combinations.csv`：固定纬带/经带面积加权指标。
- `tables/heat_share_bins_9_combinations.csv`：固定热应激频率区间的条件比例和占时率。
- `tables/correlations_9_combinations.csv`：网格与城市的描述性相关。
- `tables/covariance_decomposition_9_combinations.csv`：跨年平均乘积的面积加权分解。
- `figures/grid_heat_vs_miss.png`、`figures/city_heat_vs_disagreement.png`：统计检查散点图。
"""


if __name__ == '__main__':
    main()
