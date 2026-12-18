import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import json
from pathlib import Path
import sqlite3
import sys
import zipfile

import numpy as np
from eccodes import codes_get, codes_get_array, codes_get_values, codes_new_from_message, codes_release
from netCDF4 import Dataset, num2date

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from heat_bias.project import ROOT, Run, digest, open_pointer, read_config, write_json


def main():
    cfg = read_config()
    run = Run('independent_threshold_edge_audit', cfg)
    try:
        spatial_path, _ = open_pointer(ROOT / 'data/interim/spatial/current.json', cfg, run)
        spatial = json.loads(spatial_path.read_text(encoding='utf-8'))
        catalog = json.loads(Path(spatial['catalog']).read_text(encoding='utf-8'))
        with np.load(spatial['arrays']) as source:
            flat, lat, lon = source['flat_indices'], source['latitude'], source['longitude']
        database = sqlite3.connect(Path(catalog['database']).as_uri() + '?mode=ro', uri=True)
        all_cases = []
        for year in (cfg['start_year'], cfg['end_year']):
            desc, _ = open_pointer(ROOT / 'data/interim/pairs' / f'{year}.json', cfg, run)
            panel = json.loads(desc.read_text(encoding='utf-8'))
            if digest(Path(panel['data'])) != panel['data_sha256']:
                raise AssertionError('Panel checksum changed')
            best = {}
            with Dataset(panel['data']) as ds:
                ds.set_auto_mask(False)
                for start in range(0, panel['calendar_hours'], 168):
                    t = np.asarray(ds['temperature_c'][start:start + 168, :])
                    u = np.asarray(ds['utci_c'][start:start + 168, :])
                    valid = np.isfinite(t) & np.isfinite(u)
                    for variable, arr in (('temperature', t), ('utci', u)):
                        for threshold in (32., 35., 38.):
                            for side in ('below', 'at_or_above'):
                                eligible = valid & ((arr < threshold) if side == 'below' else (arr >= threshold))
                                distance = np.where(eligible, abs(arr - threshold), np.inf)
                                pos = int(np.argmin(distance))
                                closest = float(distance.flat[pos])
                                key = (variable, threshold, side)
                                if np.isfinite(closest) and (key not in best or closest < best[key]['distance']):
                                    local_row, cell = np.unravel_index(pos, arr.shape)
                                    best[key] = dict(variable=variable, threshold_c=threshold, side=side,
                                                     distance=closest, row=int(start + local_row), cell=int(cell),
                                                     temperature_c=float(t[local_row, cell]), utci_c=float(u[local_row, cell]))
                    run.guard.check()
            if len(best) != 12:
                raise AssertionError('Missing near-threshold examples')
            for case in best.values():
                local = np.datetime64(f'{year}-01-01T00', 'h') + np.timedelta64(case['row'], 'h')
                utc = local - np.timedelta64(cfg['utc_offset_hours'], 'h')
                stamp = str(utc.astype('datetime64[s]'))
                day = str(utc.astype('datetime64[D]'))
                hour = int((utc - utc.astype('datetime64[D]')) / np.timedelta64(1, 'h'))
                y, x = divmod(int(flat[case['cell']]), len(lon))
                grib_path, byte_offset, byte_length = database.execute(
                    'SELECT path,byte_offset,byte_length FROM temperature WHERE utc=?', (stamp,)).fetchone()
                with open(grib_path, 'rb') as stream:
                    stream.seek(byte_offset)
                    payload = stream.read(byte_length)
                message = codes_new_from_message(payload)
                try:
                    grib_lat = codes_get_array(message, 'latitudes')
                    grib_lon = codes_get_array(message, 'longitudes')
                    positions = np.flatnonzero((abs(grib_lat - lat[y]) < 1e-8) & (abs(grib_lon - lon[x]) < 1e-8))
                    if len(positions) != 1 or codes_get(message, 'units') != 'K' or codes_get(message, 'paramId') != 167:
                        raise AssertionError('Independent GRIB coordinate or parameter check failed')
                    raw_t = float(codes_get_values(message)[positions[0]]) - 273.15
                finally:
                    codes_release(message)
                zip_path, member = database.execute('SELECT path,member FROM utci WHERE day=?', (day,)).fetchone()
                with zipfile.ZipFile(zip_path) as archive:
                    payload = archive.read(member)
                with Dataset('raw_thermal.nc', memory=payload) as ds:
                    var = ds['utci']
                    dims = var.dimensions
                    time_name = next(name for name in ('time', 'valid_time') if name in dims)
                    lat_name = next(name for name in ('latitude', 'lat') if name in dims)
                    lon_name = next(name for name in ('longitude', 'lon') if name in dims)
                    times = num2date(ds[time_name][:], ds[time_name].units, getattr(ds[time_name], 'calendar', 'standard'), only_use_cftime_datetimes=False)
                    if times[hour].strftime('%Y-%m-%dT%H:%M:%S') != stamp:
                        raise AssertionError('Independent UTCI time check failed')
                    if not np.isclose(ds[lat_name][y], lat[y], atol=1e-8, rtol=0) or not np.isclose(ds[lon_name][x], lon[x], atol=1e-8, rtol=0):
                        raise AssertionError('Independent UTCI coordinate check failed')
                    units = str(getattr(var, 'units', '')) or cfg['thermal_units_when_missing']
                    if units.lower() != 'k':
                        raise AssertionError('Unexpected UTCI source units')
                    order = [slice(None)] * 3
                    order[dims.index(time_name)], order[dims.index(lat_name)], order[dims.index(lon_name)] = hour, y, x
                    raw_u = float(var[tuple(order)]) - 273.15
                if abs(raw_t - case['temperature_c']) > 1e-9 or abs(raw_u - case['utci_c']) > 1e-9:
                    raise AssertionError('Near-threshold raw source and panel differ')
                for target in cfg['utci_targets_c']:
                    for threshold in cfg['temperature_thresholds_c']:
                        if ((raw_t >= threshold, raw_u >= target) !=
                                (case['temperature_c'] >= threshold, case['utci_c'] >= target)):
                            raise AssertionError('Near-threshold classification differs')
                case.update(year=year, utc=stamp, latitude=float(lat[y]), longitude=float(lon[x]),
                            raw_temperature_c=raw_t, raw_utci_c=raw_u)
                all_cases.append(case)
                run.guard.check()
            print(f'threshold-edge source audit passed: {year}', flush=True)
        database.close()
        output = ROOT / 'results/reports' / (run.id + '.json')
        write_json(output, dict(status='passed', samples=all_cases, cases=len(all_cases),
                                selection='Nearest valid samples on each side of each threshold in first and last years; QA only.',
                                comparison='float64 Kelvin-to-Celsius without rounding; >=', scientific_result=False))
        run.output(output)
        run.finish()
        print(str(output), flush=True)
    except BaseException as error:
        run.finish(error)
        raise


if __name__ == '__main__':
    main()
