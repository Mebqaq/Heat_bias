from __future__ import annotations

import numpy as np
import pandas as pd

METRICS = ('heat_share', 'missed_share', 'false_share',
           'disagreement_all_hours', 'miss_fraction', 'false_positive_rate')

HEAT_BIN_EDGES = np.array([0.0, 1e-4, 1e-3, 1e-2, 5e-2], dtype=float)
HEAT_BIN_LABELS = ('0', '(0,0.01%]', '(0.01%,0.1%]', '(0.1%,1%]',
                   '(1%,5%]', '>5%')


def weighted_quantile(values, weights, probabilities):

    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    if values.ndim != 1 or values.shape != weights.shape:
        raise ValueError('Quantile inputs must be one-dimensional and aligned')
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError('Probabilities must lie in [0, 1]')
    good = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not good.any():
        return np.full(probabilities.shape, np.nan)
    values = values[good]
    weights = weights[good]
    order = np.argsort(values, kind='mergesort')
    values = values[order]
    weights = weights[order]
    cumulative = np.cumsum(weights)
    position = (cumulative - 0.5 * weights) / weights.sum()
    position = np.clip(position, 0.0, 1.0)
    return np.interp(probabilities, position, values)


def fixed_band(values, width, positive, negative):

    values = np.asarray(values, dtype=float)
    if width <= 0:
        raise ValueError('Band width must be positive')
    lower = np.floor(values / width) * width
    upper = lower + width

    def label(value, hemisphere):
        number = int(round(abs(value)))
        return f'{number}{hemisphere}'

    labels = np.array([
        f'{label(a, positive if a >= 0 else negative)}-'
        f'{label(b, positive if b >= 0 else negative)}'
        for a, b in zip(lower, upper)
    ], dtype=object)
    return lower, upper, labels


def heat_share_bin(values):

    values = np.asarray(values, dtype=float)
    result = np.full(values.shape, -1, dtype=int)
    finite = np.isfinite(values)
    result[finite & (values == 0)] = 0
    positive = finite & (values > 0)
    result[positive] = np.searchsorted(
        HEAT_BIN_EDGES[1:], values[positive], side='left') + 1
    return result


def area_ratio(numerator, denominator, weights):

    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if not (numerator.shape == denominator.shape == weights.shape):
        raise ValueError('Area-ratio inputs must be aligned')
    top = float(np.sum(weights * numerator))
    bottom = float(np.sum(weights * denominator))
    return top / bottom if bottom > 0 else np.nan


def weighted_corr(x, y, weights=None):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if weights is None:
        weights = np.ones(x.shape, dtype=float)
    else:
        weights = np.asarray(weights, dtype=float)
    if not (x.shape == y.shape == weights.shape):
        raise ValueError('Correlation inputs must be aligned')
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(weights) & (weights > 0)
    if np.count_nonzero(good) < 2:
        return np.nan
    x, y, weights = x[good], y[good], weights[good]
    mean_x = np.average(x, weights=weights)
    mean_y = np.average(y, weights=weights)
    dx = x - mean_x
    dy = y - mean_y
    top = np.sum(weights * dx * dy)
    bottom = np.sqrt(np.sum(weights * dx * dx) * np.sum(weights * dy * dy))
    return float(top / bottom) if bottom > 0 else np.nan


def weighted_rank_corr(x, y, weights=None):


    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if weights is None:
        weights = np.ones(x.shape, dtype=float)
    else:
        weights = np.asarray(weights, dtype=float)
    if not (x.shape == y.shape == weights.shape):
        raise ValueError('Correlation inputs must be aligned')
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(weights) & (weights > 0)
    if np.count_nonzero(good) < 2:
        return np.nan
    rank_x = pd.Series(x[good]).rank(method='average').to_numpy()
    rank_y = pd.Series(y[good]).rank(method='average').to_numpy()
    return weighted_corr(rank_x, rank_y, weights[good])


def weighted_slope(x, y, weights=None):

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if weights is None:
        weights = np.ones(x.shape, dtype=float)
    else:
        weights = np.asarray(weights, dtype=float)
    if not (x.shape == y.shape == weights.shape):
        raise ValueError('Slope inputs must be aligned')
    good = np.isfinite(x) & np.isfinite(y) & np.isfinite(weights) & (weights > 0)
    if np.count_nonzero(good) < 2:
        return np.nan
    x, y, weights = x[good], y[good], weights[good]
    mean_x = np.average(x, weights=weights)
    mean_y = np.average(y, weights=weights)
    variance = np.sum(weights * (x - mean_x) ** 2)
    if variance <= 0:
        return np.nan
    return float(np.sum(weights * (x - mean_x) * (y - mean_y)) / variance)
