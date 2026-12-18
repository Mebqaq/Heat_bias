from pathlib import Path
import sqlite3,zipfile
import numpy as np
from netCDF4 import Dataset,num2date
from eccodes import codes_get,codes_get_values,codes_new_from_message,codes_release


class EnvironmentStream:
    def __init__(self,dbpath,lat,lon,yy,xx):
        self.db=sqlite3.connect(Path(dbpath).as_uri()+'?mode=ro',uri=True)
        self.lat,self.lon,self.yy,self.xx=lat,lon,yy,xx
        self.plat,self.plon=lat[yy],lon[xx]
        self.handles={};self.archives={};self.decoded_messages=0;self.mrt_days=0
        self.paths=set()

    def meteorology(self,day,param,keep):
        records=self.db.execute('select utc,path,byte_offset,byte_length from meteorology where param_id=? and utc>=? and utc<? order by utc',
             (param,day+'T00:00:00',str(np.datetime64(day)+1)+'T00:00:00')).fetchall()
        if len(records)!=24:raise ValueError('Incomplete raw meteorology '+day)
        out=np.full((24,len(self.yy)),np.nan)
        for h,(stamp,path,offset,length) in enumerate(records):
            assert stamp==f'{day}T{h:02d}:00:00'
            if not keep[h]:continue
            if path not in self.handles:self.handles[path]=open(path,'rb')
            stream=self.handles[path];stream.seek(offset);msg=codes_new_from_message(stream.read(length))
            try:
                assert codes_get(msg,'paramId')==param and codes_get(msg,'step')==0 and codes_get(msg,'scanningMode')==0
                assert codes_get(msg,'validityDate')==int(day.replace('-','')) and codes_get(msg,'validityTime')==h*100
                nx,ny=int(codes_get(msg,'Ni')),int(codes_get(msg,'Nj'))
                x0,y0=codes_get(msg,'longitudeOfFirstGridPointInDegrees'),codes_get(msg,'latitudeOfFirstGridPointInDegrees')
                dx,dy=codes_get(msg,'iDirectionIncrementInDegrees'),codes_get(msg,'jDirectionIncrementInDegrees')
                ix=np.rint((self.plon-x0)/dx).astype(int);iy=np.rint((y0-self.plat)/dy).astype(int)
                assert np.all((ix>=0)&(ix<nx)&(iy>=0)&(iy<ny))
                assert np.allclose(x0+ix*dx,self.plon,rtol=0,atol=1e-7) and np.allclose(y0-iy*dy,self.plat,rtol=0,atol=1e-7)
                assert str(codes_get(msg,'units'))==('K' if param==168 else 'm s**-1')
                val=codes_get_values(msg).reshape(ny,nx)
                if codes_get(msg,'bitmapPresent'):val[val==codes_get(msg,'missingValue')]=np.nan
                out[h]=val[iy,ix];self.decoded_messages+=1;self.paths.add(path)
            finally:codes_release(msg)
        return out

    def radiant(self,day):
        row=self.db.execute('select path,member,crc from mrt where day=?',(day,)).fetchone()
        if row is None:raise ValueError('Missing MRT day '+day)
        path,member,crc=row
        if path not in self.archives:self.archives[path]=zipfile.ZipFile(path)
        archive=self.archives[path];assert archive.getinfo(member).CRC==crc
        raw=archive.read(member)
        with Dataset('memory_mrt.nc',memory=raw) as ds:
            var=ds['mrt'];dims=var.dimensions
            time=next(n for n in ('time','valid_time') if n in dims)
            y=next(n for n in ('latitude','lat') if n in dims);x=next(n for n in ('longitude','lon') if n in dims)
            assert np.array_equal(ds[y][:],self.lat) and np.array_equal(ds[x][:],self.lon)
            stamps=num2date(ds[time][:],ds[time].units,getattr(ds[time],'calendar','standard'),only_use_cftime_datetimes=False)
            assert len(stamps)==24 and all(stamps[h].strftime('%Y-%m-%dT%H:%M:%S')==f'{day}T{h:02d}:00:00' for h in range(24))
            assert (str(getattr(var,'units','')) or 'K').lower()=='k'
            arr=np.transpose(np.ma.filled(var[:],np.nan).astype(float),[dims.index(time),dims.index(y),dims.index(x)])
            out=arr[:,self.yy,self.xx]-273.15
        self.paths.add(path);self.mrt_days+=1
        return out

    def close(self):
        for f in self.handles.values():f.close()
        for z in self.archives.values():z.close()
        self.db.close()
