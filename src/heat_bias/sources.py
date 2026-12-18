from __future__ import annotations
import json
import logging
import re
import sqlite3
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from eccodes import codes_new_from_message, codes_get, codes_get_values, codes_release
from netCDF4 import Dataset, num2date

from .project import ROOT, resolve_source, source_fingerprint, validate_sources, write_json, digest


def to_celsius(values, units):
    arr = np.asarray(np.ma.filled(values, np.nan), dtype=np.float64)
    if str(units).lower() in ('k', 'kelvin'):
        arr = arr - 273.15
    elif str(units).lower() not in ('c', 'degc', 'celsius', 'degrees_celsius'):
        raise ValueError(f'Unsupported temperature units: {units!r}')

    return arr


def thermal_day(path, member, cfg, values=True):
    with zipfile.ZipFile(path) as archive:
        payload = archive.read(member)
    with Dataset('memory.nc', memory=payload) as dataset:
        variable = dataset.variables['utci']
        dims = variable.dimensions
        names = [next(n for n in choices if n in dims) for choices in
                 (('time','valid_time'), ('latitude','lat'), ('longitude','lon'))]
        if len(dims) != 3:
            raise ValueError(f'Unexpected UTCI dimensions: {dims}')
        tv = dataset.variables[names[0]]
        dates = num2date(tv[:], tv.units, getattr(tv, 'calendar', 'standard'), only_use_cftime_datetimes=False)
        times = np.array([np.datetime64(d.strftime('%Y-%m-%dT%H:%M:%S'), 's') for d in dates])
        lat = np.asarray(dataset.variables[names[1]][:], dtype=np.float64)
        lon = np.asarray(dataset.variables[names[2]][:], dtype=np.float64)
        declared = str(getattr(variable, 'units', ''))
        units = declared or cfg['thermal_units_when_missing']
        to_celsius([273.15], units)
        data = np.transpose(to_celsius(variable[:], units), [dims.index(n) for n in names]) if values else None
    if len(times) != 24 or times[0] != times[0].astype('datetime64[D]') or not np.all(np.diff(times) == np.timedelta64(1,'h')):
        raise ValueError(f'UTCI day must contain exactly 24 UTC hours: {member}')
    if len(lat) < 2 or len(lon) < 2 or not np.all(np.diff(lat) < 0) or not np.all(np.diff(lon) > 0):
        raise ValueError('UTCI grid must be north-to-south and west-to-east')
    return times, lat, lon, data, dict(declared_units=declared, used_units=units)


def grib_metadata(payload):
    handle = codes_new_from_message(payload)
    try:
        fields = ['paramId','validityDate','validityTime','step','units','Ni','Nj','scanningMode',
                  'latitudeOfFirstGridPointInDegrees','longitudeOfFirstGridPointInDegrees',
                  'iDirectionIncrementInDegrees','jDirectionIncrementInDegrees']
        return {key: codes_get(handle,key) for key in fields}
    finally:
        codes_release(handle)


def inventory(cfg, run):
    out = ROOT / 'data/catalog' / run.id
    out.mkdir(parents=True)
    db_path = out / 'sources.sqlite'
    db = sqlite3.connect(str(db_path) + '.partial')
    db.executescript('''
      CREATE TABLE temperature (utc TEXT PRIMARY KEY, path TEXT, byte_offset INTEGER, byte_length INTEGER);
      CREATE TABLE utci (day TEXT PRIMARY KEY, path TEXT, member TEXT, crc INTEGER);
    ''')
    fingerprints, checks = [], []
    gribs = sorted(resolve_source(cfg['sources']['grib_dir']).glob('*.grib'))
    zips = sorted(resolve_source(cfg['sources']['thermal_zip_dir']).glob('*.zip'))
    if not gribs or not zips:
        raise FileNotFoundError('Both raw GRIB and thermal ZIP inputs are required')
    first_day = datetime(cfg['start_year'],1,1)
    end_day = datetime(cfg['end_year']+1,1,1)
    for path in gribs:
        fingerprint = source_fingerprint(path)
        fingerprints.append(fingerprint)
        batch, count, grid_seen = [], 0, set()
        with path.open('rb') as stream:
            position = 0
            while position < fingerprint['bytes']:
                stream.seek(position)
                header = stream.read(8)
                if len(header) != 8 or header[:4] != b'GRIB' or header[7] != 1:
                    raise ValueError(f'Expected supplied GRIB1 format: {path}:{position}')
                size = int.from_bytes(header[4:7], 'big')
                if size < 60 or size >= 0x800000 or position + size > fingerprint['bytes']:
                    raise ValueError('Invalid or unsupported GRIB1 message length')
                section_size_bytes = stream.read(3)
                section_size = int.from_bytes(section_size_bytes, 'big')
                if not 28 <= section_size < size - 12:
                    raise ValueError('Invalid product section')
                pds = section_size_bytes + stream.read(section_size - 3)
                if pds[8] == 167:
                    if pds[3] != 128 or pds[4] != 98 or pds[9] != 1 or pds[16] or pds[18:21] != b'\x00\x00\x00':
                        raise ValueError('Only ECMWF instantaneous surface temperature is supported')
                    stamp = datetime((pds[24]-1)*100+pds[12], pds[13],pds[14],pds[15])
                    if not pds[7] & 128:
                        raise ValueError('Missing explicit grid definition')
                    prefix = stream.read(3)
                    grid_size = int.from_bytes(prefix,'big')
                    if not 28 <= grid_size < size - section_size - 12:
                        raise ValueError('Invalid grid definition')
                    grid_bytes = prefix + stream.read(grid_size-3)
                    if grid_bytes not in grid_seen or count % 10000 == 0:
                        stream.seek(position)
                        meta = grib_metadata(stream.read(size))
                        if (meta['paramId'] != 167 or meta['step'] != 0 or meta['units'] != 'K' or meta['scanningMode'] != 0
                            or meta['validityDate'] != int(stamp.strftime('%Y%m%d')) or meta['validityTime'] != stamp.hour*100):
                            raise ValueError('Fast GRIB header disagrees with ecCodes')
                        grid_seen.add(grid_bytes)
                        checks.append(dict(path=str(path), offset=position, metadata=meta))
                    if first_day <= stamp < end_day:
                        batch.append((stamp.isoformat(), str(path), position, size))
                    count += 1
                stream.seek(position+size-4)
                if stream.read(4) != b'7777':
                    raise ValueError('GRIB trailer missing')
                position += size
                if len(batch) >= 4096:
                    db.executemany('INSERT INTO temperature VALUES (?,?,?,?)', batch)
                    batch.clear()
                    run.guard.check()
        db.executemany('INSERT INTO temperature VALUES (?,?,?,?)', batch)
        db.commit()
        logging.info('Indexed %s: %d temperature records', path.name, count)
    for path in zips:
        fingerprints.append(source_fingerprint(path))
        with zipfile.ZipFile(path) as archive:
            for item in archive.infolist():
                match = re.search(r'ECMWF_utci_(\d{8})_', item.filename)
                if match:
                    day = datetime.strptime(match[1], '%Y%m%d')
                    if first_day <= day < end_day:
                        db.execute('INSERT INTO utci VALUES (?,?,?,?)', (day.date().isoformat(),str(path),item.filename,item.CRC))
        run.guard.check()
    expected_days = (end_day-first_day).days
    counts = dict(temperature_hours=db.execute('SELECT COUNT(*) FROM temperature').fetchone()[0], utci_days=db.execute('SELECT COUNT(*) FROM utci').fetchone()[0])
    if counts != dict(temperature_hours=expected_days*24,utci_days=expected_days):
        raise ValueError(f'Incomplete raw date coverage: {counts}')
    row = db.execute('SELECT path,member FROM utci ORDER BY day LIMIT 1').fetchone()
    times, lat, lon, _, units = thermal_day(*row,cfg,values=False)
    grid_path = out / 'grid.npz'
    np.savez_compressed(grid_path, latitude=lat,longitude=lon)
    db.commit()
    if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
        raise ValueError('SQLite integrity failure')
    db.close()
    Path(str(db_path)+'.partial').replace(db_path)
    metadata_path = out / 'catalog.json'
    write_json(metadata_path, dict(database=str(db_path),database_sha256=digest(db_path),grid=str(grid_path),grid_sha256=digest(grid_path),
                                   raw_sources=fingerprints, counts=counts, units_probe=units, grib_checks=checks))
    for path in (db_path,grid_path,metadata_path):
        run.output(path)
    return metadata_path


class PairedReader:
    def __init__(self, catalog_path, cfg):
        self.cfg = cfg
        self.catalog = json.loads(Path(catalog_path).read_text(encoding='utf-8'))
        for key in ('database','grid'):
            if digest(Path(self.catalog[key])) != self.catalog[key+'_sha256']:
                raise ValueError(f'Catalog {key} checksum mismatch')
        validate_sources(self.catalog['raw_sources'])
        self.db = sqlite3.connect(Path(self.catalog['database']).as_uri() + '?mode=ro', uri=True)
        with np.load(self.catalog['grid']) as data:
            self.lat,self.lon = data['latitude'],data['longitude']
        self.handles = {}
        self.maps = {}

    def close(self):
        self.db.close()
        for stream in self.handles.values():
            stream.close()

    def read_day(self, day):
        key = np.datetime_as_string(np.datetime64(day,'D'))
        row = self.db.execute('SELECT path,member FROM utci WHERE day=?',(key,)).fetchone()
        if row is None:
            raise KeyError(f'No UTCI source for {key}')
        times,lat,lon,utci,_ = thermal_day(*row,self.cfg)
        if str(times[0].astype('datetime64[D]')) != key or not np.array_equal(lat,self.lat) or not np.array_equal(lon,self.lon):
            raise ValueError('UTCI file date or coordinates disagree with catalog')
        temperature = np.full_like(utci,np.nan)
        rows = self.db.execute('SELECT utc,path,byte_offset,byte_length FROM temperature WHERE utc>=? AND utc<? ORDER BY utc',
                               (key+'T00:00:00',str(np.datetime64(day,'D')+1)+'T00:00:00')).fetchall()
        if len(rows) != 24:
            raise ValueError(f'Expected 24 temperature records: {key}')
        for hour,(stamp,path,offset,length) in enumerate(rows):
            if np.datetime64(stamp,'s') != times[hour]:
                raise ValueError('Temperature/UTCI timestamps do not align')
            if path not in self.handles:
                self.handles[path] = open(path,'rb')
            stream = self.handles[path]
            stream.seek(offset)
            handle = codes_new_from_message(stream.read(length))
            try:
                if codes_get(handle,'paramId') != 167 or codes_get(handle,'step') != 0 or codes_get(handle,'scanningMode') != 0:
                    raise ValueError('Temperature record metadata changed')
                date = datetime.fromisoformat(stamp)
                if codes_get(handle,'validityDate') != int(date.strftime('%Y%m%d')) or codes_get(handle,'validityTime') != date.hour*100:
                    raise ValueError('Temperature validity time changed')
                ni,nj = int(codes_get(handle,'Ni')),int(codes_get(handle,'Nj'))
                x0,y0 = codes_get(handle,'longitudeOfFirstGridPointInDegrees'),codes_get(handle,'latitudeOfFirstGridPointInDegrees')
                dx,dy = codes_get(handle,'iDirectionIncrementInDegrees'),codes_get(handle,'jDirectionIncrementInDegrees')
                grid_key = (ni,nj,x0,y0,dx,dy)
                if grid_key not in self.maps:
                    x,y = x0+np.arange(ni)*dx,y0-np.arange(nj)*dy
                    ix,iy = np.rint((self.lon-x0)/dx).astype(int),np.rint((y0-self.lat)/dy).astype(int)
                    if np.any(ix<0) or np.any(ix>=ni) or np.any(iy<0) or np.any(iy>=nj) or not np.allclose(x[ix],self.lon,rtol=0,atol=1e-7) or not np.allclose(y[iy],self.lat,rtol=0,atol=1e-7):
                        raise ValueError('GRIB coordinates cannot match the UTCI grid exactly')
                    self.maps[grid_key] = (iy,ix)
                iy,ix = self.maps[grid_key]
                values = codes_get_values(handle).reshape(nj,ni)
                if codes_get(handle,'bitmapPresent'):
                    values[values == codes_get(handle,'missingValue')] = np.nan
                temperature[hour] = to_celsius(values[np.ix_(iy,ix)],codes_get(handle,'units'))
            finally:
                codes_release(handle)
        return times,temperature,utci
