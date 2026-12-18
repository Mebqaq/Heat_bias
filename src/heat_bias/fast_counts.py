import numpy as np


def classify_periods(temperature, utci, months, targets, thresholds):
    temperature = np.asarray(temperature)
    utci = np.asarray(utci)
    months = np.asarray(months)
    if temperature.ndim != 2 or temperature.shape != utci.shape or len(months) != len(temperature):
        raise ValueError('Expected aligned hours by cells and one month label per hour')
    if len(months) % 24 or not np.all(months[1:] >= months[:-1]) or set(months) != set(range(1, 13)):
        raise ValueError('Expected a complete chronological local calendar year')
    month_starts = np.array([np.flatnonzero(months == month)[0] for month in range(1, 13)])

    def group(mask):
        annual = mask.sum(axis=0, keepdims=True)
        monthly = np.add.reduceat(mask.astype(np.int32), month_starts, axis=0)
        hourly = mask.reshape(-1, 24, mask.shape[1]).sum(axis=0)
        return np.concatenate((annual, monthly, hourly), axis=0).astype(np.int32)

    pair = np.isfinite(temperature) & np.isfinite(utci)
    valid = group(pair)
    air_masks = [pair & (temperature >= threshold) for threshold in thresholds]
    heat_masks = [pair & (utci >= target) for target in targets]
    air_counts = [group(mask) for mask in air_masks]
    heat_counts = [group(mask) for mask in heat_masks]
    counts = np.empty((len(targets), len(thresholds), 37, temperature.shape[1], 4), dtype=np.int32)
    for k, heat in enumerate(heat_masks):
        for r, air in enumerate(air_masks):
            hit = group(heat & air)
            missed = heat_counts[k] - hit
            false = air_counts[r] - hit
            correct = valid - hit - missed - false
            counts[k, r] = np.stack((hit, missed, false, correct), axis=-1)
    if np.any(counts < 0):
        raise AssertionError('Marginal reconstruction produced a negative state count')
    return counts, valid
