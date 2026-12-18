import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import json
from pathlib import Path
import sqlite3
import sys
import zipfile

from eccodes import codes_get, codes_get_values, codes_new_from_message, codes_release
from netCDF4 import Dataset, num2date
import numpy as np
import pandas as pd
import thermofeel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from heat_bias.project import ROOT, Run, digest, open_pointer, read_config, write_json
from heat_bias.sources import PairedReader


LOCATIONS = [('Beijing', 116.4, 39.9), ('Shanghai', 121.5, 31.2), ('Guangzhou', 113.3, 23.1),
             ('Urumqi', 87.6, 43.8), ('Lhasa', 91.1, 29.65), ('Chengdu', 104.1, 30.7),
             ('Harbin', 126.6, 45.8), ('Xian', 108.9, 34.3), ('Wuhan', 114.3, 30.6),
             ('Kunming', 102.7, 25.0)]
LAGS = list(range(-12, 13))


def grib_points(db, day, param, lat, lon):
    end = str(np.datetime64(day, 'D') + 1)
    records = db.execute('SELECT utc,path,byte_offset,byte_length FROM meteorology WHERE param_id=? AND utc>=? AND utc<? ORDER BY utc',
                         (param, day + 'T00:00:00', end + 'T00:00:00')).fetchall()
    if len(records) != 24:
        raise AssertionError('Missing independent meteorological source hours')
    output = np.full((24, len(lat)), np.nan)
    units_seen = set()
    handles = {}
    try:
        for hour, (utc, path, offset, length) in enumerate(records):
            if utc != f'{day}T{hour:02d}:00:00':
                raise AssertionError('Meteorological source timestamp is not consecutive')
            if path not in handles:
                handles[path] = open(path, 'rb')
            stream = handles[path]
            stream.seek(offset)
            message = codes_new_from_message(stream.read(length))
            try:
                if (codes_get(message, 'paramId') != param or codes_get(message, 'step') != 0
                        or codes_get(message, 'scanningMode') != 0
                        or codes_get(message, 'validityDate') != int(day.replace('-', ''))
                        or codes_get(message, 'validityTime') != hour * 100):
                    raise AssertionError('Meteorological field metadata mismatch')
                units = str(codes_get(message, 'units'))
                units_seen.add(units)
                nx, ny = int(codes_get(message, 'Ni')), int(codes_get(message, 'Nj'))
                x0, y0 = codes_get(message, 'longitudeOfFirstGridPointInDegrees'), codes_get(message, 'latitudeOfFirstGridPointInDegrees')
                dx, dy = codes_get(message, 'iDirectionIncrementInDegrees'), codes_get(message, 'jDirectionIncrementInDegrees')
                ix, iy = np.rint((lon - x0) / dx).astype(int), np.rint((y0 - lat) / dy).astype(int)
                if (np.any(ix < 0) or np.any(ix >= nx) or np.any(iy < 0) or np.any(iy >= ny)
                        or not np.allclose(x0 + ix * dx, lon, rtol=0, atol=1e-7)
                        or not np.allclose(y0 - iy * dy, lat, rtol=0, atol=1e-7)):
                    raise AssertionError('Meteorological grid coordinates do not match selected UTCI cells')
                values = codes_get_values(message).reshape(ny, nx)
                if codes_get(message, 'bitmapPresent'):
                    values[values == codes_get(message, 'missingValue')] = np.nan
                output[hour] = values[iy, ix]
            finally:
                codes_release(message)
    finally:
        for handle in handles.values():
            handle.close()
    expected = {'K'} if param == 168 else {'m s**-1'}
    if units_seen != expected:
        raise AssertionError(f'Unexpected units for {param}: {units_seen}')
    return output


def thermal_points(db, day, y, x, reference_lat, reference_lon, cfg):
    path, member = db.execute('SELECT path,member FROM mrt WHERE day=?', (day,)).fetchone()
    with zipfile.ZipFile(path) as archive:
        raw = archive.read(member)
    with Dataset('mrt_sample.nc', memory=raw) as ds:
        variable = ds['mrt']
        dims = variable.dimensions
        tname = next(n for n in ('time', 'valid_time') if n in dims)
        yname = next(n for n in ('latitude', 'lat') if n in dims)
        xname = next(n for n in ('longitude', 'lon') if n in dims)
        stamps = num2date(ds[tname][:], ds[tname].units, getattr(ds[tname], 'calendar', 'standard'), only_use_cftime_datetimes=False)
        if len(stamps) != 24 or any(stamps[h].strftime('%Y-%m-%dT%H:%M:%S') != f'{day}T{h:02d}:00:00' for h in range(24)):
            raise AssertionError('MRT timestamps mismatch')
        if not np.array_equal(ds[yname][:], reference_lat) or not np.array_equal(ds[xname][:], reference_lon):
            raise AssertionError('MRT and UTCI coordinates differ')
        units = str(getattr(variable, 'units', '')) or cfg['thermal_units_when_missing']
        if units.lower() != 'k':
            raise AssertionError('MRT must use the documented Kelvin unit')
        array = np.transpose(np.asarray(np.ma.filled(variable[:], np.nan), dtype=np.float64),
                             [dims.index(tname), dims.index(yname), dims.index(xname)])
        history = str(getattr(ds, 'history', ''))
    return array[:, y, x], member, history


def main():
    cfg = read_config()
    run = Run('independent_2021_time_alignment_diagnostic', cfg)
    reader = None
    db = None
    try:
        env_path, _ = open_pointer(ROOT / 'data/catalog/environment_current.json', cfg, run)
        env = json.loads(env_path.read_text(encoding='utf-8'))
        if digest(Path(env['database'])) != env['database_sha256']:
            raise AssertionError('Environmental catalog changed')
        spatial_path, _ = open_pointer(ROOT / 'data/interim/spatial/current.json', cfg, run)
        support_path, _ = open_pointer(ROOT / 'data/processed/support_current.json', cfg, run)
        spatial = json.loads(spatial_path.read_text(encoding='utf-8'))
        support = json.loads(support_path.read_text(encoding='utf-8'))
        with np.load(spatial['arrays']) as ds:
            lat, lon, flat = ds['latitude'], ds['longitude'], ds['flat_indices']
        with np.load(support['arrays']) as ds:
            selected = np.flatnonzero(ds['selected'])
        yy, xx = np.divmod(flat[selected], len(lon))
        sample_indices = []
        sample_info = []
        for name, requested_lon, requested_lat in LOCATIONS:
            distance = ((lon[xx] - requested_lon) * np.cos(np.deg2rad(requested_lat)))**2 + (lat[yy] - requested_lat)**2
            nearest = int(np.argmin(distance))
            sample_indices.append(selected[nearest])
            sample_info.append(dict(name=name, requested_lon=requested_lon, requested_lat=requested_lat,
                                    cell_index=int(selected[nearest]), latitude=float(lat[yy[nearest]]), longitude=float(lon[xx[nearest]])))
        sample_indices = np.asarray(sample_indices)
        if len(set(sample_indices)) != len(sample_indices):
            raise AssertionError('Predefined places resolved to duplicate grid cells')
        y, x = np.divmod(flat[sample_indices], len(lon))
        point_lat, point_lon = lat[y], lon[x]
        reader = PairedReader(spatial['catalog'], cfg)
        db = sqlite3.connect(Path(env['database']).as_uri() + '?mode=ro', uri=True)
        base_hours = np.arange(24)
        regular_days = [f'{year}-{month:02d}-15' for year in (2020, 2021, 2022) for month in (1, 4, 5, 7, 10)]


        boundaries = ['2021-04-28', '2021-04-29', '2021-04-30', '2021-12-30', '2021-12-31', '2022-01-01']
        days = sorted(set(regular_days + boundaries))
        rows = []
        histories = []
        for day in days:
            stamps, temp_c, _ = reader.read_day(np.datetime64(day, 'D'))
            t = temp_c[:, y, x] + 273.15
            utc_parts, radiant_parts = [], []
            for offset in (-1, 0, 1):
                adjacent = str(np.datetime64(day, 'D') + np.timedelta64(offset, 'D'))
                _, _, adjacent_utci = reader.read_day(np.datetime64(adjacent, 'D'))
                adjacent_mrt, member, history = thermal_points(db, adjacent, y, x, lat, lon, cfg)
                utc_parts.append(adjacent_utci[:, y, x] + 273.15)
                radiant_parts.append(adjacent_mrt)
                if offset == 0:
                    histories.append(dict(day=day, mrt_member=member, mrt_history=history))
            u, mrt = np.concatenate(utc_parts), np.concatenate(radiant_parts)
            td = grib_points(db, day, 168, point_lat, point_lon)
            east = grib_points(db, day, 165, point_lat, point_lon)
            north = grib_points(db, day, 166, point_lat, point_lon)
            air, dew, wind = t[base_hours], td[base_hours], np.hypot(east[base_hours], north[base_hours])
            wind_used = np.maximum(wind, 0.5)
            vapour_hardy = thermofeel.calculate_saturation_vapour_pressure(dew)
            vapour_td = (thermofeel.calculate_saturation_vapour_pressure(air)
                         * thermofeel.calculate_relative_humidity_percent(air, dew) / 100)
            saturation = thermofeel.calculate_saturation_vapour_pressure(air)
            valid = (np.isfinite(air) & np.isfinite(dew) & np.isfinite(wind) & np.isfinite(vapour_hardy)
                     & np.isfinite(vapour_td) & (air >= 223.15) & (air <= 323.15) & (wind <= 17)
                     & (vapour_hardy >= 0) & (vapour_hardy <= 50) & (vapour_td >= 0) & (vapour_td <= 50)
                     & (vapour_hardy <= saturation * 1.001) & (vapour_td <= saturation * 1.001))
            for lag in LAGS:
                radiant = mrt[24 + base_hours + lag]
                delta = radiant - air
                valid &= np.isfinite(radiant) & np.isfinite(u[24 + base_hours + lag]) & (delta >= -30) & (delta <= 70)
            if not valid.any():
                raise AssertionError('No common valid sample for every tested time lag')
            for method, vapour in (('hardy_dewpoint', vapour_hardy), ('thermofeel_relative_humidity', vapour_td)):
                for lag in LAGS:
                    predicted = thermofeel.calculate_utci(air[valid], wind_used[valid], mrt[24 + base_hours + lag][valid], ehPa=vapour[valid])
                    observed = u[24 + base_hours + lag][valid]
                    error = predicted - observed
                    rows.append(dict(day=day, year=int(day[:4]), month=int(day[5:7]), humidity_method=method,
                                     lag_hours=lag, n=int(valid.sum()), mae_c=float(np.mean(abs(error))),
                                     bias_c=float(np.mean(error)), p95_absolute_error_c=float(np.quantile(abs(error), .95)),
                                     low_wind_fraction=float(np.mean(wind[valid] < 0.5))))
            print(f'timing comparison completed: {day}; common samples {int(valid.sum())}', flush=True)
            run.guard.check()
        out = ROOT / 'results/tables' / run.id
        out.mkdir(parents=True)
        table = out / 'timing_lag_diagnostics.csv'
        pd.DataFrame(rows).to_csv(table, index=False)
        if len(pd.read_csv(table)) != len(days) * len(LAGS) * 2:
            raise AssertionError('Timing table readback failed')
        report = ROOT / 'results/reports' / (run.id + '.json')
        write_json(report, dict(status='diagnostic_not_official_comparison', table=str(table), table_sha256=digest(table),
                                locations=sample_info, days=days, lags_hours=LAGS, base_utc_hours=[0, 23],
                                sample_selection='15 seasonal days fixed in advance; 6 boundary days added from metadata after preliminary lag results were viewed',
                                humidity_methods=['hardy_dewpoint', 'thermofeel_relative_humidity'],
                                environment_catalog=str(env_path), environment_catalog_sha256=digest(env_path),
                                mrt_histories=histories, thermofeel_version=str(getattr(thermofeel, '__version__', 'unknown')),
                                interpretation='Lag L pairs meteorology at t with UTCI and MRT at t+L; same valid samples across all L. '
                                               'Model error and natural temporal dependence prevent exact version identification.'))
        run.output(table)
        run.output(report)
        run.finish()
        print(str(report), flush=True)
    except BaseException as error:
        run.finish(error)
        raise
    finally:
        if reader:
            reader.close()
        if db:
            db.close()


if __name__ == '__main__':
    main()
