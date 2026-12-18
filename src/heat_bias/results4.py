import numpy as np
import thermofeel

STATES = ('missed','false_positive','hit')
FIELDS = ('environment_hours','air_c','official_utci_c','vapour_hpa','wind_m_s','mrt_minus_air_c','relative_humidity_percent',
          'model_valid_hours','low_wind_clamped_hours','consistent_model_hours','reconstruction_error_c',
          'absolute_reconstruction_error_c','reconstruction_abs_error_gt1_hours',
          'alternative_reconstruction_error_c','alternative_absolute_error_c',
          'actual_model_utci_c','radiation_increment_c','vapour_increment_c','wind_increment_c',
          'no_radiation_label_flip_hours','reference_vapour_label_flip_hours','reference_wind_label_flip_hours',
          'supersaturated_environment_hours')


def utci_c(air, vapour, wind, delta):
    return thermofeel.calculate_utci_polynomial(np.asarray(air),np.asarray(air)+np.asarray(delta),
                                               np.asarray(wind),np.asarray(vapour)/10.)


def state_index(t,u,target=35.,air_threshold=35.):
    result=np.full(np.broadcast_shapes(np.shape(t),np.shape(u)),-1,np.int8)
    hot=np.asarray(u)>=target; air=np.asarray(t)>=air_threshold
    result[hot&~air]=0;result[~hot&air]=1;result[hot&air]=2
    return result


def combo_index(t,e,v,d,opts):
    edges=[opts['joint_air_breaks_c'],opts['joint_vapour_breaks_hpa'],
           opts['joint_wind_breaks_m_s'],opts['joint_radiant_breaks_c']]
    bins=[np.searchsorted(a,x,side='right') for a,x in zip(edges,(t,e,v,d))]
    shape=tuple(len(a)+1 for a in edges)
    return np.ravel_multi_index(tuple(bins),shape),shape


def event_fields(t,u,dew,wind,mrt,opts):

    e=thermofeel.calculate_saturation_vapour_pressure(dew+273.15)
    sat=thermofeel.calculate_saturation_vapour_pressure(t+273.15)
    rh=thermofeel.calculate_relative_humidity_percent(t+273.15,dew+273.15)
    delta=mrt-t
    finite=np.isfinite(t)&np.isfinite(u)&np.isfinite(dew)&np.isfinite(e)&np.isfinite(wind)&np.isfinite(mrt)&np.isfinite(rh)
    valid=(finite&(t>=opts['minimum_air_c'])&(t<=opts['maximum_air_c'])&(wind>=0)&(wind<=opts['maximum_wind_m_s'])
           &(delta>=opts['minimum_radiant_minus_air_c'])&(delta<=opts['maximum_radiant_minus_air_c'])
           &(e>=0)&(e<=opts['maximum_vapour_hpa'])&(e<=sat*opts['supersaturation_tolerance_factor']))
    values=np.zeros((len(t),len(FIELDS)),float)
    def put(name,x):values[:,FIELDS.index(name)]=x
    for name,x in [('environment_hours',finite),('air_c',np.where(finite,t,0)),('official_utci_c',np.where(finite,u,0)),
                   ('vapour_hpa',np.where(finite,e,0)),('wind_m_s',np.where(finite,wind,0)),
                   ('mrt_minus_air_c',np.where(finite,delta,0)),('relative_humidity_percent',np.where(finite,rh,0)),
                   ('model_valid_hours',valid),('low_wind_clamped_hours',valid&(wind<.5)),
                   ('supersaturated_environment_hours',finite&(e>sat))]:put(name,x)
    consistent=np.zeros(len(t),bool)
    if valid.any():
        a,ev,v,d=t[valid],e[valid],np.maximum(wind[valid],.5),delta[valid]
        calc=utci_c(a,ev,v,d)
        alt=utci_c(a,sat[valid]*rh[valid]/100.,v,d)
        no_rad=utci_c(a,ev,v,np.zeros_like(a))
        ev_ref=np.where(a>29,20.,.5*sat[valid])
        ref_e=utci_c(a,ev_ref,v,d);ref_v=utci_c(a,ev,np.full_like(a,.5),d)
        official=u[valid]>=35.;agree=(calc>=35.)==official;consistent[valid]=agree
        for name,x in [('consistent_model_hours',agree),('reconstruction_error_c',calc-u[valid]),
                       ('absolute_reconstruction_error_c',abs(calc-u[valid])),
                       ('reconstruction_abs_error_gt1_hours',abs(calc-u[valid])>1),
                       ('alternative_reconstruction_error_c',alt-u[valid]),('alternative_absolute_error_c',abs(alt-u[valid])),
                       ('actual_model_utci_c',calc),('radiation_increment_c',calc-no_rad),
                       ('vapour_increment_c',calc-ref_e),('wind_increment_c',calc-ref_v),
                       ('no_radiation_label_flip_hours',agree&((no_rad>=35.)!=official)),
                       ('reference_vapour_label_flip_hours',agree&((ref_e>=35.)!=official)),
                       ('reference_wind_label_flip_hours',agree&((ref_v>=35.)!=official))]:
            values[valid,FIELDS.index(name)]=x
    return values,finite,valid,consistent,e,delta
