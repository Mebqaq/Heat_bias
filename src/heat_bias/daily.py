import numpy as np
from .temporal import Spells

STAT_FIELDS = ['heat_days','all_heat_missed_days','partly_captured_heat_days',
               'all_hours_captured_heat_days','any_missed_heat_days','false_positive_days',
               'any_disagreement_days','heat_hours','hit_hours','miss_hours','false_hours',
               'correct_hours','daily_max_hit_days','daily_max_missed_days',
               'daily_max_false_days','daily_max_correct_days','excluded_incomplete_heat_hours']
GEO_FIELDS = ['heat_hours','hit_hours','miss_hours','false_hours','correct_hours',
              'heat_days','all_heat_missed_days','partly_captured_heat_days',
              'all_hours_captured_heat_days','any_missed_heat_days','false_positive_days',
              'any_disagreement_days','utci_max_c','temperature_max_c']


def aggregate_hours(t,u,valid,targets):

    nt,n=t.shape
    if nt%24 or u.shape!=t.shape or valid.shape!=t.shape:
        raise ValueError('Daily blocks must have complete calendar-day rows')
    nd=nt//24
    vc=valid.reshape(nd,24,n).sum(axis=1,dtype=np.uint8)
    ub=np.zeros(t.shape,np.uint8);tb=np.zeros(t.shape,np.uint8)
    for threshold in targets:
        ub+=(u>=threshold)&valid;tb+=(t>=threshold)&valid
    heat=np.stack([((ub>=i+1)&valid).reshape(nd,24,n).sum(1,dtype=np.uint8) for i in range(3)],axis=-1)
    recognized=np.stack([((tb>=j+1)&valid).reshape(nd,24,n).sum(1,dtype=np.uint8) for j in range(3)],axis=-1)
    hit=np.empty((nd,n,3,3),np.uint8)
    for i in range(3):
        for j in range(3):
            hit[:,:,i,j]=((ub>=i+1)&(tb>=j+1)&valid).reshape(nd,24,n).sum(1,dtype=np.uint8)
    tm=np.where(valid,t,-np.inf).reshape(nd,24,n).max(1)
    um=np.where(valid,u,-np.inf).reshape(nd,24,n).max(1)
    tm[vc!=24]=np.nan;um[vc!=24]=np.nan
    return vc,heat,recognized,hit,tm,um


def states(valid,heat,recognized,hit):
    h=hit.astype(np.int16)
    l=heat.astype(np.int16)-h
    f=recognized.astype(np.int16)-h
    c=valid.astype(np.int16)-heat-recognized+h
    if any(np.any(x<0) for x in (h,l,f,c)):
        raise AssertionError('Negative daily classification counts')
    return h,l,f,c


def daily_fields(valid,heat,recognized,hit):
    h,l,f,c=states(valid,heat,recognized,hit)
    ok=valid==24
    target=heat>0;rule=recognized>0
    values=[target,target&(hit==0),(hit>0)&(hit<heat),target&(hit==heat),l>0,f>0,(l+f)>0,
            heat,hit,l,f,c,target&rule,target&~rule,~target&rule,~target&~rule]
    fields=np.stack([x*ok for x in values]+[heat*(~ok)],axis=-1).astype(np.int32)
    return fields


class DayRuns(Spells):


    def __init__(self,area):
        super().__init__(area)
        self.length_counts={}

    def _finish(self,cell,length,hits,first,last,runs,left,right):
        super()._finish(cell,length,hits,first,last,runs,left,right)
        complete=~(left|right)
        for duration in np.unique(length[complete]):
            key=int(duration)
            counts=np.bincount(cell[complete&(length==duration)],minlength=self.n).astype(np.int32)
            if key not in self.length_counts:self.length_counts[key]=np.zeros(self.n,np.int32)
            self.length_counts[key]+=counts

    def exact(self):
        lengths=np.array(sorted(self.length_counts),np.int32)
        counts=np.stack([self.length_counts[int(x)] for x in lengths]) if len(lengths) else np.zeros((0,self.n),np.int32)
        return lengths,counts
