from __future__ import annotations
import numpy as np


def paired_values(score, utci):
    score, utci = np.asarray(score, dtype=np.float64), np.asarray(utci, dtype=np.float64)
    if score.shape != utci.shape or score.ndim != 1:
        raise ValueError('Expected equally shaped one-dimensional paired observations')
    keep = np.isfinite(score) & np.isfinite(utci)
    return score[keep], utci[keep]


def confusion_counts(score, utci, target, thresholds):
    score, utci = paired_values(score, utci)
    thresholds = np.atleast_1d(np.asarray(thresholds, dtype=np.float64))
    if not np.isfinite(thresholds).all():
        raise ValueError('Rule thresholds must be finite')
    positive = np.sort(score[utci >= target])
    negative = np.sort(score[utci < target])
    missed = np.searchsorted(positive, thresholds, side='left')
    correct_negative = np.searchsorted(negative, thresholds, side='left')
    return np.stack((len(positive) - missed, missed, len(negative) - correct_negative, correct_negative), axis=-1).astype(np.int64)


def rule_definitions(cfg):
    thresholds = np.asarray(cfg['temperature_thresholds_c'],dtype=np.float64)
    return thresholds, [dict(rule_id=f'air_ge_{x:g}C', temperature_threshold_c=float(x)) for x in thresholds]


def area_metrics(counts, valid, weights):

    counts = np.asarray(counts, dtype=np.float64)
    valid, weights = np.asarray(valid, dtype=np.float64), np.asarray(weights, dtype=np.float64)
    if counts.shape[-2:] != (len(valid), 4) or weights.shape != valid.shape:
        raise ValueError('Shape mismatch')
    if np.any(weights < 0) or not np.isfinite(weights).all() or weights.sum() <= 0:
        raise ValueError('Invalid area weights')
    chosen = weights > 0
    if np.any(valid[chosen] <= 0) or not np.isfinite(counts[..., chosen, :]).all() or np.any(counts[..., chosen, :] < 0):
        raise ValueError('Missing or negative values on fixed support')
    if not np.allclose(counts[..., chosen, :].sum(axis=-1), valid[chosen], rtol=0, atol=0):
        raise ValueError('H+L+F+C does not equal paired valid hours')
    shares = counts[..., chosen, :] / valid[chosen, None]
    rates = np.sum(shares * (weights[chosen] / weights.sum())[:, None], axis=-2)
    h, l, f, c = np.moveaxis(rates, -1, 0)
    def ratio(a, b):
        return np.divide(a, b, out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan), where=b > 0)
    fnr, fpr = ratio(l, h+l), ratio(f, f+c)
    disagreement = l+f
    return dict(heat_share=h+l, identified_share=h+f, hit_share=h, correct_rejection_share=c,
                missed_share=l, false_share=f, miss_fraction=fnr, false_positive_rate=fpr,
                disagreement_all_hours=disagreement, disagreement_union=ratio(disagreement,h+l+f),
                precision=ratio(h,h+f), net_share_difference=l-f)
