import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import json
import sqlite3
import sys
import zipfile
from datetime import datetime
from pathlib import Path
import numpy as np
from eccodes import codes_new_from_message,codes_get,codes_get_values,codes_get_array,codes_release
from netCDF4 import Dataset,num2date

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from heat_bias.project import ROOT,Run,read_config,open_pointer,write_json
from heat_bias.sources import PairedReader
from heat_bias.rules import confusion_counts


def main():
    cfg=read_config()
    run=Run('independent_pilot_audit',cfg)
    reader=None
    try:
        catalog_path,_=open_pointer(ROOT/'data/catalog/current.json',cfg,run)
        catalog=json.loads(catalog_path.read_text(encoding='utf-8'))
        reader=PairedReader(catalog_path,cfg)
        db=sqlite3.connect(Path(catalog['database']).as_uri()+'?mode=ro',uri=True)
        locations=[(23.0,113.25),(31.25,121.5),(39.75,116.5),(30.5,114.25),(43.75,87.5)]
        indices=[]
        for lat,lon in locations:
            y=int(np.argmin(abs(reader.lat-lat)));x=int(np.argmin(abs(reader.lon-lon)))
            if abs(reader.lat[y]-lat)>1e-8 or abs(reader.lon[x]-lon)>1e-8:
                raise ValueError('Audit location is not on the exact grid')
            indices.append((y,x))
        targets=np.asarray(cfg['utci_targets_c'])
        thresholds=np.asarray(cfg['temperature_thresholds_c'])
        total_direct=np.zeros((len(targets),len(thresholds),4),np.int64)
        max_t=max_u=0.0
        finite_pairs=0
        for day in ('2006-01-01','2006-07-15','2025-07-15'):
            times,t,u=reader.read_day(day)
            path,member=db.execute('SELECT path,member FROM utci WHERE day=?',(day,)).fetchone()
            with zipfile.ZipFile(path) as archive:
                payload=archive.read(member)
            with Dataset('audit.nc',memory=payload) as ds:
                var=ds['utci']; dims=var.dimensions
                time_name=next(n for n in ('time','valid_time') if n in dims)
                lat_name=next(n for n in ('latitude','lat') if n in dims)
                lon_name=next(n for n in ('longitude','lon') if n in dims)
                dates=num2date(ds[time_name][:],ds[time_name].units,getattr(ds[time_name],'calendar','standard'),only_use_cftime_datetimes=False)
                if [x.strftime('%Y-%m-%dT%H:%M:%S') for x in dates] != [str(x) for x in times]:
                    raise AssertionError('UTC times differ')
                units=str(getattr(var,'units','')) or cfg['thermal_units_when_missing']
                if units.lower()!='k':raise ValueError('This audit expects explicit documented K')
                raw=np.transpose(np.asarray(np.ma.filled(var[:],np.nan),dtype=np.float64),[dims.index(time_name),dims.index(lat_name),dims.index(lon_name)])-273.15
            for hour in range(24):
                stamp=datetime.fromisoformat(str(times[hour]))
                path,offset,length=db.execute('SELECT path,byte_offset,byte_length FROM temperature WHERE utc=?',(stamp.isoformat(),)).fetchone()
                with open(path,'rb') as stream:
                    stream.seek(offset); payload=stream.read(length)
                message=codes_new_from_message(payload)
                try:
                    if codes_get(message,'paramId')!=167 or codes_get(message,'units')!='K':
                        raise AssertionError('Unexpected temperature variable or units')
                    if codes_get(message,'validityDate')!=int(stamp.strftime('%Y%m%d')) or codes_get(message,'validityTime')!=stamp.hour*100:
                        raise AssertionError('Unexpected temperature validity time')
                    glat=codes_get_array(message,'latitudes');glon=codes_get_array(message,'longitudes')
                    values=codes_get_values(message)
                    for y,x in indices:
                        matches=np.flatnonzero((abs(glat-reader.lat[y])<1e-8)&(abs(glon-reader.lon[x])<1e-8))
                        if len(matches)!=1:raise AssertionError('Coordinate not uniquely matched')
                        direct_t=float(values[matches[0]])-273.15
                        direct_u=float(raw[hour,y,x])
                        if np.isfinite(direct_t) and np.isfinite(direct_u):
                            finite_pairs+=1
                            max_t=max(max_t,abs(direct_t-float(t[hour,y,x])))
                            max_u=max(max_u,abs(direct_u-float(u[hour,y,x])))
                            for i,c in enumerate(targets):
                                for j,a in enumerate(thresholds):
                                    index=0 if direct_u>=c and direct_t>=a else 1 if direct_u>=c else 2 if direct_t>=a else 3
                                    total_direct[i,j,index]+=1
                finally:
                    codes_release(message)
            for y,x in indices:
                for i,c in enumerate(targets):
                    fast=confusion_counts(t[:,y,x],u[:,y,x],c,thresholds)
                    expected=np.zeros_like(fast)
                    for tv,uv in zip(t[:,y,x],u[:,y,x]):
                        if not np.isfinite(tv) or not np.isfinite(uv):continue
                        for j,a in enumerate(thresholds):
                            state=0 if uv>=c and tv>=a else 1 if uv>=c else 2 if tv>=a else 3
                            expected[j,state]+=1
                    if not np.array_equal(fast,expected):raise AssertionError('Independent direct classification mismatch')
            run.guard.check()
        db.close()
        if max_t>1e-9 or max_u>1e-9 or finite_pairs==0:
            raise AssertionError('Values disagree with direct ecCodes / NetCDF reading')
        report=ROOT/'results/reports'/f'{run.id}.json'
        write_json(report,dict(kind='independent_real_data_pilot_audit',days=['2006-01-01','2006-07-15','2025-07-15'],
                               utc_hours=72,locations=locations,finite_grid_hours=finite_pairs,max_temperature_difference_c=max_t,
                               max_utci_difference_c=max_u,utci_targets_c=targets.tolist(),temperature_thresholds_c=thresholds.tolist(),
                               direct_counts_HLFC=total_direct.tolist(),passed=True,scientific_result=False))
        run.output(report);run.finish()
        print(str(report),flush=True)
    except BaseException as error:
        run.finish(error)
        raise
    finally:
        if reader is not None:reader.close()

if __name__=='__main__':main()
