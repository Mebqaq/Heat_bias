from pathlib import Path
import tomllib
import numpy as np

from .project import ROOT, digest


def read_policy(path=None):
    path = Path(path) if path is not None else ROOT / 'config/source_qc.toml'
    policy = tomllib.loads(path.read_text(encoding='utf-8'))
    if policy['schema_version'] != 1 or policy['study_id'] != 'heat_identification_v3':
        raise ValueError('Unexpected source quality policy')
    dates = policy['excluded_utc_days']
    if dates != sorted(set(dates)):
        raise ValueError('Excluded UTC days must be unique and sorted')
    parsed = np.asarray(dates, dtype='datetime64[D]')
    if np.isnat(parsed).any() or any(str(day) != original for day, original in zip(parsed, dates)):
        raise ValueError('Invalid UTC calendar date')
    policy['_path'] = str(path.resolve())
    policy['_sha256'] = digest(path)
    policy['_days'] = parsed
    return policy


def accepted_hours(utc_hours, policy):

    hours = np.asarray(utc_hours, dtype=np.int64)
    if hours.ndim != 1:
        raise ValueError('Expected one-dimensional UTC hour coordinates')
    dates = hours.astype('datetime64[h]').astype('datetime64[D]')
    return ~np.isin(dates, policy['_days'])
