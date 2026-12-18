import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
from datetime import datetime
import json
from pathlib import Path
import re
import sqlite3
import sys
import zipfile

from eccodes import codes_get, codes_new_from_message, codes_release

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from heat_bias.project import ROOT, Run, digest, open_pointer, publish, read_config, resolve_source, validate_sources, write_json


def main():
    cfg = read_config()
    run = Run('environment_source_inventory', cfg)
    db = None
    try:
        original_path, _ = open_pointer(ROOT / 'data/catalog/current.json', cfg, run)
        original = json.loads(original_path.read_text(encoding='utf-8'))
        validate_sources(original['raw_sources'])
        out = ROOT / 'data/catalog' / run.id
        out.mkdir(parents=True)
        database = out / 'environment.sqlite'
        partial = Path(str(database) + '.partial')
        db = sqlite3.connect(partial)
        db.executescript('''
            CREATE TABLE meteorology (param_id INTEGER, utc TEXT, path TEXT, byte_offset INTEGER,
                                      byte_length INTEGER, PRIMARY KEY(param_id,utc));
            CREATE TABLE mrt (day TEXT PRIMARY KEY, path TEXT, member TEXT, crc INTEGER);
        ''')
        params = {165: '10m_u_wind', 166: '10m_v_wind', 168: '2m_dewpoint'}
        first = datetime(cfg['start_year'], 1, 1)
        end = datetime(cfg['end_year'] + 1, 1, 1)
        checks = []
        for path in sorted(resolve_source(cfg['sources']['grib_dir']).glob('*.grib')):
            seen = set()
            counts = {param: 0 for param in params}
            batch = []
            with path.open('rb') as stream:
                position = 0
                length = path.stat().st_size
                while position < length:
                    stream.seek(position)
                    header = stream.read(8)
                    if len(header) != 8 or header[:4] != b'GRIB' or header[7] != 1:
                        raise AssertionError('Unexpected GRIB record header')
                    size = int.from_bytes(header[4:7], 'big')
                    if size < 60 or size >= 0x800000 or position + size > length:
                        raise AssertionError('Invalid GRIB record length')
                    prefix = stream.read(3)
                    n = int.from_bytes(prefix, 'big')
                    if not 28 <= n < size - 12:
                        raise AssertionError('Invalid GRIB product section')
                    pds = prefix + stream.read(n - 3)
                    param = pds[8]
                    if param in params:
                        if pds[3] != 128 or pds[4] != 98 or pds[16] or pds[18:21] != b'\x00\x00\x00' or not pds[7] & 128:
                            raise AssertionError('Unexpected meteorological record metadata')
                        stamp = datetime((pds[24] - 1) * 100 + pds[12], pds[13], pds[14], pds[15])
                        prefix = stream.read(3)
                        grid_length = int.from_bytes(prefix, 'big')
                        if not 28 <= grid_length < size - n - 12:
                            raise AssertionError('Invalid GRIB spatial metadata')
                        grid = prefix + stream.read(grid_length - 3)
                        key = (param, grid)
                        if key not in seen or counts[param] % 10000 == 0:
                            stream.seek(position)
                            msg = codes_new_from_message(stream.read(size))
                            try:
                                metadata = {key: codes_get(msg, key) for key in
                                            ('paramId', 'shortName', 'units', 'validityDate', 'validityTime',
                                             'step', 'Ni', 'Nj', 'scanningMode',
                                             'latitudeOfFirstGridPointInDegrees', 'longitudeOfFirstGridPointInDegrees',
                                             'iDirectionIncrementInDegrees', 'jDirectionIncrementInDegrees')}
                            finally:
                                codes_release(msg)
                            if (metadata['paramId'] != param or metadata['step'] != 0 or metadata['scanningMode'] != 0
                                    or metadata['validityDate'] != int(stamp.strftime('%Y%m%d')) or metadata['validityTime'] != stamp.hour * 100):
                                raise AssertionError('Fast header disagrees with ecCodes')
                            checks.append(dict(path=str(path), offset=position, metadata=metadata))
                            seen.add(key)
                        if first <= stamp < end:
                            batch.append((param, stamp.isoformat(), str(path), position, size))
                        counts[param] += 1
                    stream.seek(position + size - 4)
                    if stream.read(4) != b'7777':
                        raise AssertionError('GRIB trailer is missing')
                    position += size
                    if len(batch) >= 4096:
                        db.executemany('INSERT INTO meteorology VALUES (?,?,?,?,?)', batch)
                        batch.clear()
                        run.guard.check()
            db.executemany('INSERT INTO meteorology VALUES (?,?,?,?,?)', batch)
            db.commit()
            print(f'Indexed {path.name}: {counts}', flush=True)
        for path in sorted(resolve_source(cfg['sources']['thermal_zip_dir']).glob('*.zip')):
            with zipfile.ZipFile(path) as archive:
                for item in archive.infolist():
                    match = re.search(r'ECMWF_mrt_(\d{8})_', item.filename)
                    if match:
                        day = datetime.strptime(match[1], '%Y%m%d')
                        if first <= day < end:
                            db.execute('INSERT INTO mrt VALUES (?,?,?,?)', (day.date().isoformat(), str(path), item.filename, item.CRC))
            run.guard.check()
        db.commit()
        counts = {name: db.execute('SELECT COUNT(*) FROM meteorology WHERE param_id=?', (param,)).fetchone()[0]
                  for param, name in params.items()}
        counts['mrt_days'] = db.execute('SELECT COUNT(*) FROM mrt').fetchone()[0]
        expected_days = (end - first).days
        if any(counts[name] != expected_days * 24 for name in params.values()) or counts['mrt_days'] != expected_days:
            raise AssertionError(f'Environmental input timestamps incomplete: {counts}')
        if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
            raise AssertionError('Environmental index failed integrity check')
        db.close()
        db = None
        partial.replace(database)
        output = out / 'environment_catalog.json'
        write_json(output, dict(status='indexed_pending_value_and_unit_audit', database=str(database),
                                database_sha256=digest(database), paired_catalog=str(original_path),
                                paired_catalog_sha256=digest(original_path), counts=counts, grib_checks=checks,
                                note='Header/time inventory only; actual value validity and all variable units require separate checks.'))
        run.output(database)
        run.output(output)
        run.finish()
        publish(ROOT / 'data/catalog/environment_current.json', output, run)
        print(str(output), flush=True)
    except BaseException as error:
        if db is not None:
            db.close()
        run.finish(error)
        raise


if __name__ == '__main__':
    main()
