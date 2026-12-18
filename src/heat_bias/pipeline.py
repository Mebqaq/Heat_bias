from __future__ import annotations
import csv
import json
import logging
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from netCDF4 import Dataset

from .project import ROOT, open_pointer, resolve_source, digest, write_json
from .sources import PairedReader
from .rules import confusion_counts, rule_definitions, area_metrics


def _atomic_npz(path, **arrays):
    temporary=Path(str(path)+'.partial')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream,**arrays)
    with np.load(temporary) as check:
        for key,value in arrays.items():
            if not np.array_equal(check[key],value,equal_nan=True):
                raise ValueError(f'NPZ readback failed: {path} {key}')
    temporary.replace(path)


def _atomic_csv(path, frame):
    temporary=Path(str(path)+'.partial')
    frame.to_csv(temporary,index=False,encoding='utf-8',na_rep='')
    if len(pd.read_csv(temporary)) != len(frame):
        raise ValueError(f'CSV readback failed: {path}')
    temporary.replace(path)


def _artifact(pointer,cfg,run):
    path, info = open_pointer(ROOT/pointer,cfg,run)
    return path,json.loads(path.read_text(encoding='utf-8')),info


def _verify_files(record,keys):
    for key in keys:
        path = resolve_source(record[key])
        if digest(path) != record[key+'_sha256']:
            raise ValueError(f'Input checksum mismatch: {path}')


def weights(cfg,run,year=None):
    import geopandas as gpd
    import shapely
    catalog_path,catalog,_ = _artifact('data/catalog/current.json',cfg,run)
    _verify_files(catalog,['grid'])
    with np.load(catalog['grid']) as data:
        lat,lon = data['latitude'],data['longitude']
    dx,dy = float(np.diff(lon)[0]),float(-np.diff(lat)[0])
    if not np.allclose(np.diff(lon),dx) or not np.allclose(-np.diff(lat),dy):
        raise ValueError('Irregular grid requires explicit bounds')
    xx,yy = np.meshgrid(lon,lat)
    boxes = shapely.box(xx.ravel()-dx/2,yy.ravel()-dy/2,xx.ravel()+dx/2,yy.ravel()+dy/2)
    cells = gpd.GeoSeries(boxes,crs=4326).to_crs(cfg['equal_area_epsg'])
    boundary = resolve_source(cfg['sources']['city_boundaries'])
    cities = gpd.read_file(boundary)
    if cities.crs is None or not {'市代码','市','省'}.issubset(cities.columns):
        raise ValueError('Boundary CRS or required administrative fields are missing')
    codes = cities['市代码'].map(lambda x: str(int(x)).zfill(6))
    if codes.duplicated().any() or codes.isna().any():
        raise ValueError('City codes must be unique')
    original_area = cities.to_crs(cfg['equal_area_epsg']).geometry.area.to_numpy()
    invalid = ~cities.geometry.is_valid.to_numpy()
    cities.geometry = cities.geometry.map(shapely.make_valid)
    if not cities.geometry.is_valid.all() or cities.geometry.is_empty.any():
        raise ValueError('Boundary geometry cannot be repaired')
    projected = cities.to_crs(cfg['equal_area_epsg'])
    union = shapely.union_all(projected.geometry.array)
    hits = cells.sindex.query(union,predicate='intersects')
    full_weights = np.zeros(len(cells))
    full_weights[hits] = shapely.area(shapely.intersection(cells.array.take(hits),union))
    domain = np.flatnonzero(full_weights>0)
    lookup = np.full(len(cells),-1,dtype=int)
    lookup[domain] = np.arange(len(domain))
    overlaps,coverage,repairs = [],[],[]
    for number,geometry in enumerate(projected.geometry):
        hits = cells.sindex.query(geometry,predicate='intersects')
        values = shapely.area(shapely.intersection(cells.array.take(hits),geometry))
        for hit,area in zip(hits,values):
            if area>0:
                if lookup[hit]<0:
                    raise ValueError('City overlap outside national union')
                overlaps.append(dict(city_code=codes.iloc[number],cell=int(lookup[hit]),area_m2=float(area)))
        coverage.append(dict(city_code=codes.iloc[number],city_name=cities.iloc[number]['市'],province=cities.iloc[number]['省'],
                             administrative_area_m2=float(geometry.area),grid_covered_area_m2=float(values.sum())))
        if invalid[number]:
            repairs.append(dict(city_code=codes.iloc[number],before_m2=float(original_area[number]),after_m2=float(geometry.area)))
        run.guard.check()
    out = ROOT/'data/interim/spatial'/run.id
    out.mkdir(parents=True)
    arrays,overlap_path,coverage_path = out/'weights.npz',out/'city_overlap.csv',out/'city_coverage.csv'
    _atomic_npz(arrays,latitude=lat,longitude=lon,flat_indices=domain,area_m2=full_weights[domain],
                administrative_area_m2=np.array(union.area))
    _atomic_csv(overlap_path,pd.DataFrame(overlaps))
    _atomic_csv(coverage_path,pd.DataFrame(coverage))
    description = out/'weights.json'
    write_json(description,dict(catalog=str(catalog_path),catalog_sha256=digest(catalog_path),
                                arrays=str(arrays),arrays_sha256=digest(arrays),
                                overlap=str(overlap_path),overlap_sha256=digest(overlap_path),
                                coverage=str(coverage_path),coverage_sha256=digest(coverage_path),
                                boundary_files=[dict(path=str(p),sha256=digest(p)) for p in sorted(boundary.parent.glob(boundary.stem+'.*'))],
                                domain_cells=len(domain),cities=len(cities),geometry_repairs=repairs,
                                area_coverage=float(full_weights.sum()/union.area),epsg=cfg['equal_area_epsg']))
    for path in (arrays,overlap_path,coverage_path,description):
        run.output(path)
    logging.info('New spatial weights: %d cells, %d cities',len(domain),len(cities))
    return description,ROOT/'data/interim/spatial/current.json'


def _spatial(cfg,run):
    path,meta,info = _artifact('data/interim/spatial/current.json',cfg,run)
    _verify_files(meta,['arrays','overlap','coverage','catalog'])
    for item in meta['boundary_files']:
        if digest(resolve_source(item['path'])) != item['sha256']:
            raise ValueError('Boundary files changed')
    with np.load(meta['arrays']) as source:
        arrays = {key:source[key] for key in source.files}
    return path,meta,arrays


def local_hours(start,end):
    return np.arange(np.datetime64(start,'h'),np.datetime64(end,'h'),np.timedelta64(1,'h'))


def _read_period(reader,domain,start,end,cfg,guard):
    begin,end = np.datetime64(start,'h'),np.datetime64(end,'h')
    offset = np.timedelta64(cfg['utc_offset_hours'],'h')
    utc_first,utc_last = begin-offset,end-offset
    source_start = np.datetime64(f"{cfg['start_year']}-01-01",'D')
    for day in np.arange(utc_first.astype('datetime64[D]'),utc_last.astype('datetime64[D]')+1,np.timedelta64(1,'D')):
        if day < source_start:
            if not (begin == np.datetime64(f"{cfg['start_year']}-01-01",'h') and day == source_start-1):
                raise ValueError('Unexpected source date gap')
            continue
        times,temp,utci = reader.read_day(day)
        local = times+offset
        keep = (local>=begin)&(local<end)
        if np.any(keep):
            indices = ((local[keep]-begin)/np.timedelta64(1,'h')).astype(int)
            yield indices,temp[keep].reshape(keep.sum(),-1)[:,domain],utci[keep].reshape(keep.sum(),-1)[:,domain]
        guard.check()


def pilot(cfg,run,year=None):
    _,meta,space = _spatial(cfg,run)
    reader = PairedReader(meta['catalog'],cfg)
    domain = space['flat_indices']
    windows = [('2006-01-01','2006-01-03'),('2006-07-01','2006-08-01'),('2025-07-01','2025-08-01')]
    scan,_ = rule_definitions(cfg)
    report = dict(kind='pilot',claim='data_and_numerical_validation_only',windows=[])
    try:
        for start,end in windows:
            hours = local_hours(start,end)
            t = np.full((len(hours),len(domain)),np.nan,dtype=np.float64)
            u = np.full_like(t,np.nan)
            received = np.zeros(len(hours),bool)
            for rows,temp,utci in _read_period(reader,domain,start,end,cfg,run.guard):
                if received[rows].any():
                    raise ValueError('Duplicate local hour in pilot')
                t[rows],u[rows],received[rows] = temp,utci,True
            expected_rows = 40 if start=='2006-01-01' else len(hours)
            if int(received.sum()) != expected_rows:
                raise AssertionError('Local calendar boundary mismatch')
            chosen = np.unique(np.r_[np.arange(0,len(domain),max(1,len(domain)//40)),np.argmax(np.nansum(u>=32,axis=0))])
            nonzero = np.zeros(4,dtype=np.int64)
            for cell in chosen:
                keep = np.isfinite(t[:,cell])&np.isfinite(u[:,cell])
                for target in cfg['utci_targets_c']:
                    fast = confusion_counts(t[:,cell],u[:,cell],target,scan)
                    slow = []
                    for threshold in scan:
                        a,b = t[keep,cell]>=threshold,u[keep,cell]>=target
                        slow.append([np.sum(a&b),np.sum(~a&b),np.sum(a&~b),np.sum(~a&~b)])
                    if not np.array_equal(fast,slow):
                        raise AssertionError('Sorted counts disagree with direct Boolean counts')
                    nonzero += fast.sum(axis=0)
            report['windows'].append(dict(start=start,end_exclusive=end,calendar_hours=len(hours),source_hours=int(received.sum()),
                                           paired_hours=int((np.isfinite(t)&np.isfinite(u)).sum()),audit_cells=len(chosen),
                                           audited_HLFC=nonzero.tolist(),passed=True))
            logging.info('Pilot passed %s: %d/%d source hours',start,received.sum(),len(hours))
    finally:
        reader.close()
    totals = np.array([item['audited_HLFC'] for item in report['windows']]).sum(axis=0)
    if np.any(totals==0):
        raise AssertionError('Pilot must cover nonzero examples of all four states')
    report['passed']=True
    path = ROOT/'results/reports'/f'{run.id}.json'
    write_json(path,report)
    run.output(path)
    return path,None


def pairs(cfg,run,year=None):
    spatial_path,meta,space = _spatial(cfg,run)
    _,acceptance,_ = _artifact('data/processed/pilot_acceptance_current.json',cfg,run)
    if acceptance.get('status') != 'accepted' or acceptance.get('spatial_sha256') != digest(spatial_path) or acceptance.get('catalog_sha256') != digest(Path(meta['catalog'])):
        raise ValueError('Annual production requires the accepted pilot for the same spatial weights and catalog')
    reader = PairedReader(meta['catalog'],cfg)
    domain = space['flat_indices']
    begin,end = f'{year}-01-01',f'{year+1}-01-01'
    hours = local_hours(begin,end)
    out = ROOT/'data/interim/pairs'/run.id
    out.mkdir(parents=True)
    path = out/f'pairs_{year}.nc'
    temporary = Path(str(path)+'.partial')
    received = np.zeros(len(hours),bool)
    valid = np.zeros(len(domain),np.int32)
    try:
        with Dataset(temporary,'w') as ds:
            ds.createDimension('time',len(hours)); ds.createDimension('cell',len(domain))
            tv = ds.createVariable('utc_hours','i8',('time',))
            tv.units = 'hours since 1970-01-01 00:00:00 UTC'
            tv[:] = (hours-np.timedelta64(cfg['utc_offset_hours'],'h')).astype('datetime64[h]').astype(np.int64)
            ds.createVariable('flat_index','i4',('cell',))[:] = domain
            for name in ('temperature_c','utci_c'):
                variable = ds.createVariable(name,'f8',('time','cell'),fill_value=np.nan,zlib=True,complevel=1,
                                             chunksizes=(24,min(256,len(domain))))
                variable.units = 'degC'
            ds.setncatts(dict(study_id=cfg['study_id'],config_sha256=cfg['_sha256'],year=year,
                             local_utc_offset_hours=cfg['utc_offset_hours'],spatial_sha256=digest(spatial_path),
                             catalog_sha256=digest(Path(meta['catalog'])),calendar_hours=len(hours)))
            for rows,temp,utci in _read_period(reader,domain,begin,end,cfg,run.guard):
                if received[rows].any():
                    raise ValueError('Duplicate local hours')
                ds['temperature_c'][rows,:]=temp
                ds['utci_c'][rows,:]=utci
                received[rows]=True
                valid += (np.isfinite(temp)&np.isfinite(utci)).sum(axis=0).astype(np.int32)
                if int(rows[-1])%744 < 24:
                    logging.info('Paired %d: %d/%d local hours',year,received.sum(),len(hours))
            ds.createVariable('valid_hours','i4',('cell',))[:] = valid
            ds.createVariable('source_hour_present','i1',('time',))[:] = received.astype(np.int8)
    finally:
        reader.close()
    expected_source = len(hours)-(8 if year==cfg['start_year'] else 0)
    if int(received.sum())!=expected_source:
        raise ValueError('Unexpected missing source hours')
    with Dataset(temporary) as ds:
        ds.set_auto_mask(False)
        if len(ds.dimensions['time'])!=len(hours) or not np.array_equal(ds['valid_hours'][:],valid):
            raise ValueError('Panel readback failed')

        recounted = np.zeros(len(domain),np.int32)
        for row in range(0,len(hours),168):
            recounted += (np.isfinite(ds['temperature_c'][row:row+168,:]) & np.isfinite(ds['utci_c'][row:row+168,:])).sum(axis=0).astype(np.int32)
            run.guard.check()
        if not np.array_equal(valid,recounted):
            raise ValueError('Panel valid-hour recount failed')
    temporary.replace(path)
    description = out/'panel.json'
    write_json(description,dict(year=year,data=str(path),data_sha256=digest(path),spatial=str(spatial_path),spatial_sha256=digest(spatial_path),
                                calendar_hours=len(hours),source_hours=int(received.sum()),cells=len(domain),
                                valid_min=int(valid.min()),valid_max=int(valid.max()),kind='annual_candidate_not_fixed_support'))
    run.output(path); run.output(description)
    return description,ROOT/'data/interim/pairs'/f'{year}.json'


def support(cfg,run,year=None):
    from .source_qc import accepted_hours,read_policy
    qc=read_policy(ROOT/'config/source_qc.toml')
    run.input(Path(qc['_path']))
    shutil.copyfile(qc['_path'],run.directory/'source_qc.toml')
    spatial_path,meta,space = _spatial(cfg,run)
    selected = np.ones(len(space['flat_indices']),bool)
    panels=[]; exclusions=[]
    for y in range(cfg['start_year'],cfg['end_year']+1):
        path,panel,_ = _artifact(f'data/interim/pairs/{y}.json',cfg,run)
        _verify_files(panel,['data','spatial'])
        if panel['year']!=y or panel['spatial_sha256']!=digest(spatial_path):
            raise ValueError('Annual panel identity/spatial support mismatch')
        with Dataset(panel['data']) as ds:
            ds.set_auto_mask(False)
            expected=len(local_hours(f'{y}-01-01',f'{y+1}-01-01'))
            if panel['calendar_hours'] != expected or len(ds.dimensions['time']) != expected:
                raise ValueError('Panel length differs from local calendar year')
            if not np.array_equal(ds['flat_index'][:],space['flat_indices']):
                raise ValueError('Panel grid identity differs from spatial weights')
            valid_hours=np.asarray(ds['valid_hours'][:])
            if np.any(valid_hours<0) or np.any(valid_hours>expected):
                raise ValueError('Invalid annual valid-hour counts')
            allowed=accepted_hours(ds['utc_hours'][:],qc)
            if len(allowed)!=expected: raise ValueError('Annual UTC coordinate length mismatch')
            excluded=np.flatnonzero(~allowed)
            if len(excluded):
                actual=(np.isfinite(ds['temperature_c'][excluded,:])&np.isfinite(ds['utci_c'][excluded,:])).sum(axis=0)
                valid_hours=valid_hours-actual
            if np.any(valid_hours<0): raise ValueError('Invalid source-quality-adjusted valid counts')
            selected &= valid_hours/expected >= cfg['minimum_annual_valid_fraction']
            exclusions.append(dict(year=y,utc_hours_excluded=int(len(excluded))))
        panels.append(dict(year=y,description=str(path),sha256=digest(path)))
        run.guard.check()
    if not selected.any():
        raise ValueError('No full-period common cells')
    overlap = pd.read_csv(meta['overlap'],dtype={'city_code':str})
    city = pd.read_csv(meta['coverage'],dtype={'city_code':str})
    accepted_area = overlap.loc[selected[overlap['cell'].to_numpy()]].groupby('city_code')['area_m2'].sum()
    city['common_area_m2'] = city['city_code'].map(accepted_area).fillna(0)
    city['common_administrative_fraction'] = city['common_area_m2']/city['administrative_area_m2']
    city['eligible'] = city['common_administrative_fraction']>=cfg['minimum_city_area_coverage_fraction']
    out = ROOT/'data/processed/support'/run.id
    out.mkdir(parents=True)
    arrays,city_path,description = out/'support.npz',out/'city_eligibility.csv',out/'support.json'
    _atomic_npz(arrays,selected=selected,area_m2=space['area_m2'],flat_indices=space['flat_indices'])
    _atomic_csv(city_path,city)
    write_json(description,dict(spatial=str(spatial_path),spatial_sha256=digest(spatial_path),arrays=str(arrays),arrays_sha256=digest(arrays),
                                cities=str(city_path),cities_sha256=digest(city_path),panels=panels,selected_cells=int(selected.sum()),
                                source_qc=str(Path(qc['_path'])),source_qc_sha256=qc['_sha256'],source_qc_exclusions=exclusions,
                                common_administrative_fraction=float(space['area_m2'][selected].sum()/space['administrative_area_m2']),
                                eligible_cities=int(city['eligible'].sum()),total_cities=len(city),years=list(range(cfg['start_year'],cfg['end_year']+1))))
    for p in (arrays,city_path,description): run.output(p)
    return description,ROOT/'data/processed/support_current.json'


def _support(cfg,run):
    path,meta,info = _artifact('data/processed/support_current.json',cfg,run)
    _verify_files(meta,['arrays','cities','spatial','source_qc'])
    with np.load(meta['arrays']) as ds:
        arrays={key:ds[key] for key in ds.files}
    return path,meta,arrays


def _panel(meta,y):
    entry=next(item for item in meta['panels'] if item['year']==y)
    path=resolve_source(entry['description'])
    if digest(path)!=entry['sha256']:
        raise ValueError('Panel description changed after common-support selection')
    panel=json.loads(path.read_text(encoding='utf-8'))
    _verify_files(panel,['data'])
    return panel


def evaluate(cfg,run,year=None):
    from .fast_counts import classify_periods
    from .fast_area import area_metrics_sparse
    from .source_qc import accepted_hours,read_policy
    from scipy.sparse import csr_matrix
    support_path,meta,space=_support(cfg,run)
    qc=read_policy(meta['source_qc'])
    if qc['_sha256']!=meta['source_qc_sha256']: raise ValueError('Source quality policy changed')
    run.input(Path(qc['_path']))
    shutil.copyfile(qc['_path'],run.directory/'source_qc.toml')
    indices=np.flatnonzero(space['selected'])
    thresholds,definitions=rule_definitions(cfg)
    targets=cfg['utci_targets_c']
    panel=_panel(meta,year)
    times=local_hours(f'{year}-01-01',f'{year+1}-01-01')
    dates=pd.DatetimeIndex(times)
    periods=[('annual',0)]+[('month',i) for i in range(1,13)]+[('hour_beijing',i) for i in range(24)]
    counts=np.empty((len(targets),len(thresholds),len(periods),len(indices),4),np.int32)
    valid=np.zeros((len(periods),len(indices)),np.int32)
    with Dataset(panel['data']) as ds:
        ds.set_auto_mask(False)
        if len(ds.dimensions['time'])!=len(times) or panel['calendar_hours']!=len(times):
            raise ValueError('Panel is not a complete local calendar-year array')
        if not np.array_equal(ds['flat_index'][:],space['flat_indices']):
            raise ValueError('Panel grid identity differs from fixed support')
        allowed=accepted_hours(ds['utc_hours'][:],qc)
        if len(allowed)!=len(times): raise ValueError('Annual UTC coordinate length mismatch')
        chunking=ds['temperature_c'].chunking()
        if chunking=='contiguous':
            block=min(int(cfg['runtime']['cell_block_size']),1024)
        elif isinstance(chunking,list) and len(chunking)==2 and 1<=chunking[1]<=1024:
            block=int(chunking[1])
        else:
            raise ValueError('Annual panel needs bounded spatial reads')
        processed=0
        for start in range(0,len(space['selected']),block):
            stop=min(start+block,len(space['selected']))
            local=np.flatnonzero(space['selected'][start:stop])
            if not len(local):
                continue

            t=np.asarray(ds['temperature_c'][:,start:stop])[:,local]
            u=np.asarray(ds['utci_c'][:,start:stop])[:,local]
            u[~allowed,:]=np.nan
            block_counts,block_valid=classify_periods(t,u,dates.month.to_numpy(),targets,thresholds)
            end=processed+len(local)
            counts[:,:,:,processed:end,:]=block_counts
            valid[:,processed:end]=block_valid
            processed=end
            run.guard.check()
            if start%1024==0: logging.info('Classified %d/%d common cells',processed,len(indices))
        if processed != len(indices):
            raise ValueError('Not every fixed-support cell was classified')
    if not np.array_equal(counts[:,:,:, :, :].sum(axis=-1), np.broadcast_to(valid,(len(targets),len(thresholds),*valid.shape))):
        raise ValueError('Four-state counts do not conserve valid hours')
    if not np.array_equal(counts[:,:,1:13].sum(axis=2),counts[:,:,0]) or not np.array_equal(counts[:,:,13:37].sum(axis=2),counts[:,:,0]):
        raise ValueError('Monthly or local-hour counts do not sum to annual counts')
    weights=space['area_m2'][indices]
    spatial=json.loads(Path(meta['spatial']).read_text(encoding='utf-8'))
    _verify_files(spatial,['overlap'])
    overlap=pd.read_csv(spatial['overlap'],dtype={'city_code':str})
    cities=pd.read_csv(meta['cities'],dtype={'city_code':str})
    groups=[('ALL','数据支持行政研究域',weights)]
    mapping=np.full(len(space['selected']),-1,dtype=int); mapping[indices]=np.arange(len(indices))
    for row in cities.itertuples():
        if row.eligible:
            pieces=overlap.loc[(overlap['city_code']==row.city_code)&space['selected'][overlap['cell'].to_numpy()]]
            city_weights=np.zeros(len(indices)); city_weights[mapping[pieces['cell'].to_numpy()]]=pieces['area_m2'].to_numpy()
            groups.append((row.city_code,row.city_name,city_weights))
    totals=np.asarray([group[2].sum() for group in groups])
    if np.any(totals<=0): raise ValueError('A geographic group has no fixed-support area')
    weight_matrix=csr_matrix(np.stack([group[2]/total for group,total in zip(groups,totals)]))
    rows=[]
    support_digest=digest(support_path)
    for p,(period_type,period_value) in enumerate(periods):
        values=area_metrics_sparse(counts[:,:,p,:,:],valid[p],weight_matrix)
        for g,(code,name,_) in enumerate(groups):
            for k,target in enumerate(targets):
                for r,definition in enumerate(definitions):
                    row=dict(year=year,geography='national' if code=='ALL' else 'city',code=code,name=name,utci_target_c=target,
                             **definition,period_type=period_type,period_value=period_value,
                             area_m2=float(totals[g]),support_sha256=support_digest,run_id=run.id)
                    row.update({key:float(value[g,k,r]) for key,value in values.items()})
                    rows.append(row)
        run.guard.check()
    out=ROOT/'results/tables'/run.id
    out.mkdir(parents=True)
    table=out/'metrics_annual_month_hour.csv'; raw=out/'grid_counts.npz'; description=out/'evaluation.json'
    temp_table=Path(str(table)+'.partial')
    pd.DataFrame(rows).to_csv(temp_table,index=False,na_rep='')
    if len(pd.read_csv(temp_table,dtype={'code':str})) != len(rows): raise ValueError('Summary table readback failed')
    temp_table.replace(table)
    temp_raw=Path(str(raw)+'.partial')
    with temp_raw.open('wb') as handle:
        np.savez_compressed(handle,counts_HLFC=counts,valid_hours=valid,cell_indices=indices)
    with np.load(temp_raw) as check:
        if not np.array_equal(check['counts_HLFC'],counts) or not np.array_equal(check['valid_hours'],valid):
            raise ValueError('Grid count readback failed')
    temp_raw.replace(raw)
    write_json(description,dict(year=year,table=str(table),table_sha256=digest(table),counts=str(raw),counts_sha256=digest(raw),
                                support=str(support_path),support_sha256=digest(support_path),periods=periods,
                                source_qc=str(Path(qc['_path'])),source_qc_sha256=qc['_sha256'],source_qc_excluded_hours=int((~allowed).sum()),
                                utci_targets_c=targets,temperature_thresholds_c=thresholds.tolist(),
                                primary_disagreement_denominator=cfg['primary_disagreement_denominator'],
                                secondary_disagreement_denominator='target_or_air_positive',
                                rate_units='fractions_0_to_1',rows=len(rows)))
    for p in (table,raw,description): run.output(p)
    return description,ROOT/'data/processed'/f'evaluation_{year}.json'
