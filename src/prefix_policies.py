import numpy as np

from audit_reduction import prune


def reduce_options(c, z, w, mask):
    reduced, _ = prune(np.where(mask, c, np.inf), z, w)
    valid = np.isfinite(reduced)
    # Merge nearly identical columns with a certified additive loss: changing
    # one row changes the product objective by at most its weighted L1 distance.
    # These occur on edges whose probability of a visit is almost zero.
    error = 0.0
    for i, row in enumerate(valid):
        ids = np.flatnonzero(row)
        if len(ids) < 2:
            continue
        features = np.column_stack([c[i, ids], z[i, ids] * w])
        _, first, group = np.unique(
            features.round(12), axis=0, return_index=True, return_inverse=True
        )
        if len(first) == len(ids):
            continue
        replacement = features[first[group.reshape(-1)]]
        error += np.abs(features - replacement).sum(axis=1).max()
        row[ids] = False
        row[ids[first]] = True
    return valid, error
