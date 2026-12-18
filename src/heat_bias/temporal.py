import numpy as np


FIELDS = ['count', 'heat_hours', 'captured_hours', 'whole_miss_count',
          'full_capture_count', 'partial_capture_count', 'onset_delay_sum',
          'end_loss_sum', 'internal_miss_sum', 'onset_delayed_count',
          'end_truncated_count', 'internally_fragmented_count', 'captured_run_sum']


class Spells:
    def __init__(self, area):
        self.area = np.asarray(area, float)
        self.n = len(area)
        self.stats = np.zeros((6, self.n, len(FIELDS)), np.int64)
        self.all_heat = np.zeros(self.n, np.int64)
        self.all_hits = np.zeros(self.n, np.int64)
        self.censored = np.zeros((self.n, 3), np.int64)
        self.hist = {}
        self.pending = None
        self.previous_valid = np.zeros(self.n, bool)
        self.last_hour = None

    def _hist(self, key, values, cells):
        h = np.bincount(values, weights=self.area[cells])
        old = self.hist.get(key, np.zeros(0))
        size = max(len(old), len(h))
        out = np.zeros(size)
        out[:len(old)] += old
        out[:len(h)] += h
        self.hist[key] = out

    def _finish(self, cell, length, hits, first, last, runs, left, right):
        if not len(cell):
            return
        np.add.at(self.all_heat, cell, length)
        np.add.at(self.all_hits, cell, hits)
        cens = left | right
        for k, value in enumerate((np.ones(len(cell), int), length, hits)):
            np.add.at(self.censored[:, k], cell[cens], value[cens])
        take = ~cens
        c, l, h, f, z, r = [a[take] for a in (cell, length, hits, first, last, runs)]
        if not len(c):
            return
        detected = h > 0
        delay = np.where(detected, f, 0)
        tail = np.where(detected, l - 1 - z, 0)
        internal = np.where(detected, l - h - delay - tail, 0)
        if np.any(internal < 0) or np.any(h > l):
            raise AssertionError('Invalid spell arithmetic')
        bins = np.searchsorted([2, 3, 6, 12, 24], l, side='right')
        values = [np.ones(len(c), int), l, h, ~detected, h == l,
                  detected & (h < l), delay, tail, internal, delay > 0,
                  tail > 0, internal > 0, r]
        for k, v in enumerate(values):
            np.add.at(self.stats[:, :, k], (bins, c), v)
        for label, mask in [('whole_miss', ~detected), ('full_capture', h == l),
                            ('partial_capture', detected & (h < l))]:
            self._hist(('duration', label), l[mask], c[mask])
        for label, v in [('onset_delay', delay), ('end_loss', tail),
                         ('internal_miss', internal)]:
            self._hist((label, 'detected'), v[detected], c[detected])

    def feed(self, heat, identified, valid, utc_hours):
        heat = np.asarray(heat, bool)
        valid = np.asarray(valid, bool)
        if heat.shape != valid.shape or heat.shape[1] != self.n:
            raise ValueError('Spell shape mismatch')
        if np.any(heat & ~valid):
            raise ValueError('Heat at invalid observation')
        hours = np.asarray(utc_hours, np.int64)
        if np.any(np.diff(hours) != 1) or (self.last_hour is not None and hours[0] != self.last_hour + 1):
            raise ValueError('Nonconsecutive panel clock: supply missing hours as invalid')
        nt = len(hours)
        hit = heat & identified
        prev = self.pending
        prev_active = np.zeros(self.n, bool)
        if prev is not None:
            prev_active[prev['cell']] = True
            close = ~heat[0, prev['cell']]
            if close.any():
                vals = [prev[k][close] for k in ('cell', 'length', 'hits', 'first', 'last', 'runs', 'left')]
                self._finish(*vals, ~valid[0, prev['cell'][close]])

        stride = nt + 1
        flat_heat = np.zeros((self.n, stride), bool)
        flat_heat[:, :nt] = heat.T
        fh = flat_heat.ravel()
        edges = np.diff(np.r_[False, fh, False].astype(np.int8))
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        cell = starts // stride
        start, end = starts % stride, ends % stride
        length = end - start
        flat_hit = np.zeros_like(flat_heat)
        flat_hit[:, :nt] = hit.T
        hh = flat_hit.ravel()
        cs = np.r_[0, np.cumsum(hh, dtype=np.int32)]
        hits = cs[ends] - cs[starts]
        positions = np.flatnonzero(hh)
        ix = np.searchsorted(positions, starts)
        iz = np.searchsorted(positions, ends) - 1
        first = np.full(len(starts), -1, np.int64)
        last = np.full(len(starts), -1, np.int64)
        got = hits > 0
        first[got] = positions[ix[got]] - starts[got]
        last[got] = positions[iz[got]] - starts[got]
        onsets = hh & ~np.r_[False, hh[:-1]]
        cs = np.r_[0, np.cumsum(onsets, dtype=np.int32)]
        runs = cs[ends] - cs[starts]
        left = ~valid[np.maximum(start - 1, 0), cell]
        at_start = start == 0
        left[at_start] = ~self.previous_valid[cell[at_start]]
        if prev is not None:
            merge = at_start & prev_active[cell]
            idx = np.full(self.n, -1, int)
            idx[prev['cell']] = np.arange(len(prev['cell']))
            pi = idx[cell[merge]]
            pl = prev['length'][pi]
            ph = prev['hits'][pi]
            first[merge] = np.where(ph > 0, prev['first'][pi],
                                    np.where(hits[merge] > 0, pl + first[merge], -1))
            last[merge] = np.where(hits[merge] > 0, pl + last[merge], prev['last'][pi])
            runs[merge] += prev['runs'][pi] - (prev['last_hit'][pi] & hit[0, cell[merge]])
            length[merge] += pl
            hits[merge] += ph
            left[merge] = prev['left'][pi]
        done = end < nt
        self._finish(*[v[done] for v in (cell, length, hits, first, last, runs, left)],
                     ~valid[end[done], cell[done]])
        pending = ~done
        self.pending = {k: v[pending] for k, v in zip(
            ('cell', 'length', 'hits', 'first', 'last', 'runs', 'left'),
            (cell, length, hits, first, last, runs, left))}
        self.pending['last_hit'] = hit[-1, cell[pending]]
        self.previous_valid = valid[-1].copy()
        self.last_hour = int(hours[-1])

    def finish(self):
        p = self.pending
        if p is not None:
            self._finish(*[p[k] for k in ('cell', 'length', 'hits', 'first', 'last', 'runs', 'left')],
                         np.ones(len(p['cell']), bool))
        self.pending = None


def solar_rebin(counts, longitudes):


    out = np.zeros_like(counts, dtype=float)
    offset = (np.asarray(longitudes) - 120) / 15
    lo = np.floor(offset).astype(int)
    f = offset - lo
    expand = (slice(None),) + (None,) * (counts.ndim - 2)
    for hour in range(24):
        cells = np.arange(len(offset))
        np.add.at(out, ((hour + lo) % 24, cells), counts[hour] * (1 - f)[expand])
        np.add.at(out, ((hour + lo + 1) % 24, cells), counts[hour] * f[expand])
    return out
