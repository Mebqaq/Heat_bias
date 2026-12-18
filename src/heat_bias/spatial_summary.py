import numpy as np


class GridSummary:
    def __init__(self, shape, years):
        self.shape = tuple(shape)
        self.years = tuple(years)
        if not self.years or len(set(self.years)) != len(self.years):
            raise ValueError('Years must be non-empty and unique')
        self.center = float(np.mean(self.years))
        self.x2 = float(np.sum((np.array(self.years) - self.center) ** 2))
        self.totals = np.zeros((*self.shape, 4), dtype=np.int64)
        self.valid_total = np.zeros(self.shape, dtype=np.int64)
        self.means = {k: np.zeros(self.shape, dtype=np.float64) for k in self.keys()}
        self.slopes = {k: np.zeros(self.shape, dtype=np.float64) for k in self.keys()}
        self.defined = {k: np.zeros(self.shape, dtype=np.int16) for k in self.keys()}
        self.seen = set()

    @staticmethod
    def keys():
        return ('heat_share', 'missed_share', 'false_share', 'disagreement_all_hours',
                'miss_fraction', 'false_positive_rate')

    def add(self, year, counts, valid):
        if year not in self.years or year in self.seen:
            raise ValueError('Unexpected or repeated year')
        counts = np.asarray(counts)
        valid = np.broadcast_to(np.asarray(valid), self.shape)
        if counts.shape != (*self.shape, 4) or np.any(valid <= 0) or np.any(counts < 0):
            raise ValueError('Invalid grid counts or valid-hour denominator')
        if not np.array_equal(counts.sum(axis=-1), valid):
            raise ValueError('Grid states do not sum to valid hours')
        h, l, f, c = (counts[..., i].astype(np.float64) for i in range(4))
        values = {'heat_share': (h + l) / valid, 'missed_share': l / valid,
                  'false_share': f / valid, 'disagreement_all_hours': (l + f) / valid,
                  'miss_fraction': np.divide(l, h + l, out=np.full(self.shape, np.nan), where=(h + l) > 0),
                  'false_positive_rate': np.divide(f, f + c, out=np.full(self.shape, np.nan), where=(f + c) > 0)}
        self.totals += counts
        self.valid_total += valid
        for key, value in values.items():
            good = np.isfinite(value)
            self.means[key][good] += value[good]
            self.slopes[key][good] += (year - self.center) * value[good]
            self.defined[key][good] += 1
        self.seen.add(year)

    def finish(self):
        if self.seen != set(self.years):
            raise ValueError('Not every fixed-support year has been loaded')
        result = {}
        for key in self.keys():
            n = self.defined[key]
            result['annual_mean_' + key] = np.divide(self.means[key], n, out=np.full(self.shape, np.nan), where=n > 0)
            result['defined_years_' + key] = n.copy()

            result['trend_' + key + '_pp_per_decade'] = np.divide(
                1000 * self.slopes[key], self.x2, out=np.full(self.shape, np.nan), where=(n == len(self.years)) & (self.x2 > 0))
        h, l, f, c = (self.totals[..., i] for i in range(4))
        result.update(valid_hours=self.valid_total, hit_hours=h, missed_hours=l, false_hours=f, correct_hours=c,
                      target_hours=h + l,
                      pooled_miss_fraction=np.divide(l, h + l, out=np.full(self.shape, np.nan), where=(h + l) > 0),
                      pooled_false_positive_rate=np.divide(f, f + c, out=np.full(self.shape, np.nan), where=(f + c) > 0))
        return result
