import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import json
import logging
import shutil
import sys
import tomllib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from netCDF4 import Dataset
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from heat_bias.project import load_generated, annual_count_sources
from heat_bias.project import ROOT, Run, read_config, digest, write_json
from heat_bias.source_qc import read_policy, accepted_hours
from heat_bias.temporal import Spells, FIELDS, solar_rebin


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def checked(path, expected, run):
    path = Path(path)
    run.input(path)
    if run.record['inputs'][-1]['sha256'] != expected:
        raise ValueError(f'Input digest mismatch: {path}')
    return path


def geography(support, space, selected, run):
    cities = pd.read_csv(checked(support['cities'], support['cities_sha256'], run), dtype={'city_code': str})
    overlap = pd.read_csv(checked(space['overlap'], space['overlap_sha256'], run), dtype={'city_code': str})
    mapping = np.full(len(selected), -1, int)
    mapping[np.flatnonzero(selected)] = np.arange(selected.sum())
    overlap = overlap.loc[selected[overlap.cell.to_numpy()]].copy()
    overlap['position'] = mapping[overlap.cell.to_numpy()]
    meta = [dict(code='ALL', name='National', province='ALL')]
    weights = [np.load(support['arrays'])['area_m2'][selected]]
    for row in cities.loc[cities.eligible].itertuples():
        pieces = overlap.loc[overlap.city_code == row.city_code]
        w = np.zeros(selected.sum())
        np.add.at(w, pieces.position.to_numpy(), pieces.area_m2.to_numpy())
        weights.append(w)
        meta.append(dict(code=row.city_code, name=row.city_name, province=row.province))
    weights = np.asarray(weights)
    areas = weights.sum(axis=1)
    return pd.DataFrame(meta), csr_matrix(weights / areas[:, None]), areas


def weighted(matrix, a):

    b = np.moveaxis(a, -2, 0)
    z = matrix @ b.reshape(len(b), -1)
    return np.moveaxis(z.reshape((matrix.shape[0],) + b.shape[1:]), 0, -2)


def ratio(a, b):
    return np.divide(a, b, out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan), where=b > 0)


def profile_rows(counts, meta, kind, values, utci=35, temperature=35):
    rows = []
    for p, value in enumerate(values):
        for g, row in enumerate(meta.to_dict('records')):
            h, l, f, c = counts[p, g]
            rows.append(dict(**row, period_type=kind, period_value=int(value), utci_c=utci,
                             temperature_c=temperature, hit=h, miss=l, false_positive=f,
                             correct_rejection=c, miss_fraction=ratio(l, h+l).item(),
                             false_positive_rate=ratio(f, f+c).item(),
                             disagreement=ratio(l+f, h+l+f+c).item()))
    return rows


def main():
    cfg = read_config()
    protocol_path = ROOT / 'config/results3.toml'
    protocol = tomllib.loads(protocol_path.read_text(encoding='utf-8'))
    run = Run('results3_temporal_explore', cfg)
    out = ROOT / 'results/results3' / run.id
    out.mkdir(parents=True)
    try:
        run.input(protocol_path)
        shutil.copyfile(protocol_path, run.directory / 'results3.toml')
        support_path = load_generated('data/processed/support_current.json', cfg, run)
        protocol['support'] = str(support_path)
        run.input(support_path)
        support = read_json(support_path)
        checked(support['arrays'], support['arrays_sha256'], run)
        space = read_json(checked(support['spatial'], support['spatial_sha256'], run))
        checked(space['arrays'], space['arrays_sha256'], run)
        with np.load(support['arrays']) as z:
            selected = z['selected']
            area = z['area_m2'][selected]
            flat_indices = z['flat_indices']
        n = int(selected.sum())
        with np.load(space['arrays']) as z:
            longitude = z['longitude'][flat_indices[selected] % len(z['longitude'])]
        meta, wm, geoarea = geography(support, space, selected, run)
        if n != 14783 or len(meta) != 358:
            raise ValueError('Unexpected fixed support')
        qc = read_policy()
        checked(qc['_path'], support['source_qc_sha256'], run)
        registry = {r['year']: r for r in annual_count_sources(cfg, run)}
        joint = np.zeros((12, 24, n, 4), np.int32)
        primary_period = np.zeros((37, len(meta), 4))
        national9 = np.zeros((3, 3, 37, 4))
        spells = Spells(area)
        year_qa = []
        jumps = np.zeros((24, 5))
        boundary = np.zeros((24, 3))
        previous = None
        previous_heat = previous_id = previous_valid = np.zeros(n, bool)
        for panel_info in support['panels']:
            year = int(panel_info['year'])
            panel = read_json(checked(panel_info['description'], panel_info['sha256'], run))
            data = checked(panel['data'], panel['data_sha256'], run)
            evaluation = read_json(checked(registry[year]['evaluation']['path'], registry[year]['evaluation']['sha256'], run))
            counts_path = checked(registry[year]['counts']['path'], registry[year]['counts']['sha256'], run)
            yearly = np.zeros_like(joint)
            with Dataset(data) as ds:
                ds.set_auto_mask(False)
                if not np.array_equal(ds['flat_index'][:], flat_indices):
                    raise ValueError('Grid identity mismatch')
                hours = ds['utc_hours'][:]
                dates = pd.DatetimeIndex((hours + 8).astype('datetime64[h]'))
                if dates[0] != pd.Timestamp(year=year, month=1, day=1) or dates[-1] != pd.Timestamp(year=year+1, month=1, day=1)-pd.Timedelta(hours=1):
                    raise ValueError('Unexpected calendar')
                allow = accepted_hours(hours, qc)
                for month in range(1, 13):
                    month_indices = np.flatnonzero(dates.month == month)
                    for start in range(int(month_indices[0]), int(month_indices[-1])+1, protocol['block_hours']):
                        stop = min(start + protocol['block_hours'], int(month_indices[-1])+1)
                        t = np.asarray(ds['temperature_c'][start:stop, :])[:, selected]
                        u = np.asarray(ds['utci_c'][start:stop, :])[:, selected]
                        valid = np.isfinite(t) & np.isfinite(u) & allow[start:stop, None]
                        heat = (u >= protocol['episode_utci_c']) & valid
                        identified = (t >= protocol['episode_temperature_c']) & valid
                        hit = heat & identified
                        states = (hit, heat & ~identified, identified & ~heat,
                                  valid & ~heat & ~identified)
                        for k, state in enumerate(states):
                            yearly[month-1, :, :, k] += state.reshape(-1, 24, n).sum(axis=0, dtype=np.int32)
                        spells.feed(heat, identified, valid, hours[start:stop])
                        ph = np.vstack((previous_heat, heat[:-1]))
                        pi = np.vstack((previous_id, identified[:-1]))
                        pv = np.vstack((previous_valid, valid[:-1]))
                        for k, b in enumerate((heat & ~ph, ph & ~heat, identified & ~pi)):
                            q = (b & valid & pv).reshape(-1, 24, n).sum(axis=0)
                            boundary[:, k] += q @ area
                        previous_heat, previous_id, previous_valid = heat[-1].copy(), identified[-1].copy(), valid[-1].copy()

                        tt, uu, vv, hh = t, u, valid, hours[start:stop]
                        if previous is not None:
                            tt, uu, vv, hh = [np.concatenate((p, a), axis=0) for p, a in zip(previous, (t, u, valid, hh))]
                        if len(hh) >= 4:
                            ok = vv[:-3] & vv[1:-2] & vv[2:-1] & vv[3:]
                            clock = (hh[2:-1] + 8) % 24
                            w = ok * area
                            vals = [w.sum(axis=1)]
                            for a in (tt, uu):
                                delta = a[2:-1] - a[1:-2]
                                excess = delta - (a[1:-2] - a[:-3] + a[3:] - a[2:-1]) / 2
                                vals.extend([np.where(ok, delta, 0).__matmul__(area), np.where(ok, excess, 0).__matmul__(area)])
                            for k, value in enumerate(vals):
                                jumps[:, k] += np.bincount(clock, weights=value, minlength=24)
                        previous = (t[-3:].copy(), u[-3:].copy(), valid[-3:].copy(), hours[stop-3:stop].copy())
                        run.guard.check()
            with np.load(counts_path) as z:
                if not np.array_equal(z['cell_indices'], np.flatnonzero(selected)):
                    raise ValueError('Accepted evaluation support mismatch')
                c = z['counts_HLFC']
                primary = c[1, 1]
                by_month, by_hour = yearly.sum(axis=1), yearly.sum(axis=0)
                if not np.array_equal(primary[1:13], by_month) or not np.array_equal(primary[13:], by_hour):
                    raise ValueError(f'Hourly reconstruction fails accepted monthly/hourly counts in {year}')
                if not np.array_equal(primary[0], by_month.sum(axis=0)):
                    raise ValueError('Annual reconstruction fails')
                national9 += np.einsum('ijpnk,n->ijpk', c, area/area.sum(), optimize=True)
                primary_period += weighted(wm, primary)
                year_qa.append(dict(year=year, exact_grid_month_hour_match=True,
                                    jointly_valid_grid_hours=int(primary[0].sum()),
                                    heat_grid_hours=int(primary[0, :, :2].sum())))
                del c, primary
            joint += yearly
            logging.info('Reconstructed and verified %s', year)
            print(f'{year}: monthly/hourly states and fixed support verified', flush=True)
            run.guard.check()
        spells.finish()
        total = joint.sum(axis=(0, 1), dtype=np.int64)
        if not np.array_equal(spells.all_heat, total[:, 0]+total[:, 1]) or not np.array_equal(spells.all_hits, total[:, 0]):
            raise ValueError('Spell counts do not conserve every heat/hit hour')
        if not np.array_equal(spells.stats[:, :, 1].sum(axis=0)+spells.censored[:, 1], spells.all_heat):
            raise ValueError('Complete and censored spells do not conserve hours')
        grid_path = out / 'grid_temporal.npz'
        np.savez_compressed(grid_path, cell_indices=np.flatnonzero(selected), longitude=longitude,
                            area_m2=area, month_hour_HLFC=joint, spell_stats=spells.stats,
                            censored_spells=spells.censored, all_heat=spells.all_heat, all_hits=spells.all_hits,
                            spell_fields=np.array(FIELDS))
        tables = []
        def save(name, rows):
            p = out / name
            pd.DataFrame(rows).to_csv(p, index=False, encoding='utf-8-sig')
            tables.append(p)
            return p
        rows = profile_rows(primary_period[1:13], meta, 'month', range(1,13))
        rows += profile_rows(primary_period[13:], meta, 'hour_beijing', range(24))
        save('city_month_hour_primary.csv', rows)
        rows = []
        for i, utci in enumerate(cfg['utci_targets_c']):
            for j, ta in enumerate(cfg['temperature_thresholds_c']):
                for vals, kind, values in ((national9[i,j,1:13,None,:], 'month', range(1,13)),
                                           (national9[i,j,13:,None,:], 'hour_beijing', range(24))):
                    rows += profile_rows(vals, meta.iloc[:1], kind, values, utci, ta)
        save('national_month_hour_nine_thresholds.csv', rows)
        both = weighted(wm, joint).reshape(288, len(meta), 4)
        rows = profile_rows(both, meta, 'month_hour_beijing', range(288))
        for r in rows:
            r['month'], r['hour_beijing'] = r['period_value']//24+1, r['period_value']%24
        save('city_month_by_hour_primary.csv', rows)
        solar = solar_rebin(joint.sum(axis=0), longitude)
        if not np.allclose(solar.sum(axis=0), total, rtol=1e-13, atol=1e-8):
            raise ValueError('Solar alignment loses counts')
        save('city_mean_solar_hour_primary.csv', profile_rows(weighted(wm, solar), meta, 'mean_solar_hour', range(24)))
        episode = weighted(wm, spells.stats)
        censored = wm @ spells.censored
        rows = []
        for g, place in enumerate(meta.to_dict('records')):
            for b in range(7):
                value = episode.sum(axis=0)[g] if b == 6 else episode[b,g]
                record = dict(**place, duration_bin=('1','2','3-5','6-11','12-23','24+','all')[b],
                              **dict(zip(FIELDS, value)))
                detected = value[0]-value[3]
                record.update(whole_miss_fraction=ratio(value[3], value[0]).item(),
                              partial_capture_fraction=ratio(value[5], value[0]).item(),
                              full_capture_fraction=ratio(value[4], value[0]).item(),
                              mean_onset_delay_detected=ratio(value[6],detected).item(),
                              mean_end_loss_detected=ratio(value[7],detected).item(),
                              mean_internal_miss_detected=ratio(value[8],detected).item(),
                              censored_count=censored[g,0], censored_heat_hours=censored[g,1])
                rows.append(record)
        save('city_complete_spells_primary.csv', rows)
        histrows = [dict(quantity=q, status=s, hours=h, area_weight=v, weighted_count=v/area.sum())
                    for (q,s), hist in spells.hist.items() for h,v in enumerate(hist) if v > 0]
        save('national_exact_spell_distributions.csv', histrows)
        qa_rows = []
        for h in range(24):
            qa_rows.append(dict(hour_beijing=h, common_weight=jumps[h,0],
                                ta_delta=jumps[h,1]/jumps[h,0], ta_excess=jumps[h,2]/jumps[h,0],
                                utci_delta=jumps[h,3]/jumps[h,0], utci_excess=jumps[h,4]/jumps[h,0],
                                utci_onsets_area=boundary[h,0], utci_ends_area=boundary[h,1],
                                ta_onsets_area=boundary[h,2]))
        save('hourly_transition_quality.csv', qa_rows)
        meta['area_m2'] = geoarea
        save('geographies.csv', meta)
        summary = dict(status='computed_pending_independent_audit', run_id=run.id, protocol=protocol,
                       support_sha256=digest(support_path), cells=n, cities=len(meta)-1,
                       annual_checks=year_qa, primary_thresholds=[35,35], all_grid_spells=int(spells.stats[:,:,0].sum()+spells.censored[:,0].sum()),
                       censored_grid_spells=int(spells.censored[:,0].sum()),
                       complete_grid_spells=int(spells.stats[:,:,0].sum()),
                       complete_and_censored_conserve_heat_and_hits=True,
                       total_heat_grid_hours=int(spells.all_heat.sum()), total_hit_grid_hours=int(spells.all_hits.sum()),
                       spell_fields=FIELDS, grid_arrays=str(grid_path), tables=[str(p) for p in tables],
                       caution='Hourly structure retains source transitions; no hour deletion, smoothing or inferred clock repair. Spells are grid-specific sequences, not independent weather events. Nine thresholds retained for marginal profiles; spell analysis currently 35/35 only.')
        summary_path = out / 'summary.json'
        write_json(summary_path, summary)
        for p in [grid_path, *tables, summary_path]:
            run.output(p)
        run.finish()
        print(str(summary_path), flush=True)
    except BaseException as error:
        run.finish(error)
        raise


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
