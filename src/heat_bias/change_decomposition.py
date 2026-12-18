from __future__ import annotations
import numpy as np


def period_shares(counts, valid_hours):

    counts = np.asarray(counts, dtype=float)
    valid = np.asarray(valid_hours, dtype=float)
    if counts.ndim < 3 or counts.shape[-1] != 4:
        raise ValueError('Counts require year and cell axes followed by four states')
    if valid.shape != (counts.shape[0], counts.shape[-2]):
        raise ValueError('Valid hours must align with year and cell')
    if not np.isfinite(counts).all() or not np.isfinite(valid).all():
        raise ValueError('All annual counts and valid hours must be finite')
    if np.any(counts < 0) or np.any(valid <= 0):
        raise ValueError('Counts must be nonnegative and valid hours positive')
    denominator = valid.reshape((len(valid),) + (1,) * (counts.ndim - 3) + (valid.shape[1], 1))
    if not np.array_equal(counts.sum(-1), np.broadcast_to(denominator[..., 0], counts.shape[:-1])):
        raise ValueError('Four states must sum exactly to annual valid hours')
    return (counts / denominator).mean(axis=0)


def decompose(early, late):


    a, b = np.asarray(early, dtype=float), np.asarray(late, dtype=float)
    if a.shape != b.shape or a.ndim < 2 or a.shape[-1] != 4:
        raise ValueError('Aligned (..., cell, H/L/F/C) proportions required')
    for states in (a, b):
        if not np.isfinite(states).all() or np.any(states < 0):
            raise ValueError('State shares must be finite and nonnegative')
        if not np.allclose(states.sum(-1), 1, rtol=0, atol=3e-12):
            raise ValueError('State shares must sum to one')
    h0, l0, f0, c0 = np.moveaxis(a, -1, 0)
    h1, l1, f1, c1 = np.moveaxis(b, -1, 0)
    p0, p1 = h0 + l0, h1 + l1
    n0, n1 = f0 + c0, f1 + c1
    if np.any(n0 <= 0) or np.any(n1 <= 0):
        raise ValueError('This full-calendar study requires nontarget hours in both periods')
    m0 = np.divide(l0, p0, out=np.full_like(p0, np.nan), where=p0 > 0)
    m1 = np.divide(l1, p1, out=np.full_like(p1, np.nan), where=p1 > 0)
    r0, r1 = f0 / n0, f1 / n1
    both = (p0 > 0) & (p1 > 0)
    one = (p0 > 0) ^ (p1 > 0)
    dp = p1 - p0
    pmid, rmid = (p0 + p1) / 2, (r0 + r1) / 2
    miss_frequency = np.where(both, dp * (np.nan_to_num(m0) + np.nan_to_num(m1)) / 2, 0)
    miss_rate = np.where(both, pmid * (np.nan_to_num(m1) - np.nan_to_num(m0)), 0)
    support = np.where(one, l1 - l0, 0)
    nontarget_frequency = -dp * rmid
    false_rate = ((n0 + n1) / 2) * (r1 - r0)
    frequency = miss_frequency + nontarget_frequency + support
    delta = (l1 + f1) - (l0 + f0)
    residual = delta - frequency - miss_rate - false_rate
    if np.max(np.abs(residual), initial=0) > 3e-12:
        raise ArithmeticError('Midpoint components do not reproduce observed disagreement change')
    return dict(early_heat_share=p0, late_heat_share=p1,
        early_miss_fraction=m0, late_miss_fraction=m1,
        early_false_positive_rate=r0, late_false_positive_rate=r1,
        early_missed_share=l0, late_missed_share=l1,
        early_false_share=f0, late_false_share=f1,
        early_disagreement=l0 + f0, late_disagreement=l1 + f1,
        delta_disagreement=delta, delta_missed_share=l1 - l0, delta_false_share=f1 - f0,
        heat_frequency_component=frequency, miss_fraction_component=miss_rate,
        false_positive_rate_component=false_rate,
        heat_frequency_common_component=miss_frequency + nontarget_frequency,
        miss_frequency_common_component=miss_frequency,
        nontarget_frequency_component=nontarget_frequency,
        target_support_component=support,
        miss_fraction_comparable=both,
        target_support_change=(p1 > 0).astype(np.int8) - (p0 > 0).astype(np.int8),
        additivity_residual=residual)
