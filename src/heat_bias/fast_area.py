import numpy as np
from scipy.sparse import issparse


def area_metrics_sparse(counts, valid, weights):


    counts = np.asarray(counts)
    valid = np.asarray(valid)
    if counts.ndim != 4 or counts.shape[-1] != 4 or counts.shape[-2] != len(valid):
        raise ValueError('Unexpected count dimensions')
    if not issparse(weights) or weights.shape[1] != len(valid):
        raise ValueError('Expected sparse fixed geography-by-cell weights')
    if np.any(valid <= 0) or np.any(counts < 0):
        raise ValueError('Invalid cell counts or denominator')
    if not np.array_equal(counts.sum(axis=-1), np.broadcast_to(valid, counts.shape[:-1])):
        raise ValueError('Four states do not sum to valid hours')
    row_sums = np.asarray(weights.sum(axis=1)).ravel()
    if np.any(weights.data < 0) or not np.allclose(row_sums, 1., rtol=0, atol=1e-12):
        raise ValueError('Geography weights must be nonnegative and sum to one')
    n_targets, n_thresholds = counts.shape[:2]
    cell_shares = np.transpose(counts, (2, 0, 1, 3)).reshape(len(valid), -1).astype(np.float64)
    cell_shares /= valid[:, None]
    rates = (weights @ cell_shares).reshape(weights.shape[0], n_targets, n_thresholds, 4)
    h, l, f, c = np.moveaxis(rates, -1, 0)

    def ratio(a, b):
        return np.divide(a, b, out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan), where=b > 0)

    return dict(heat_share=h+l, identified_share=h+f, hit_share=h, correct_rejection_share=c,
                missed_share=l, false_share=f, miss_fraction=ratio(l, h+l),
                false_positive_rate=ratio(f, f+c), disagreement_all_hours=l+f,
                disagreement_union=ratio(l+f, h+l+f), precision=ratio(h, h+f),
                net_share_difference=l-f)
