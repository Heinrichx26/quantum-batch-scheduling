"""Li, Fan & Hong, Management Science, 2025, Procedure 2 and EC.2.5 Procedure 3."""

import numpy as np
from numba import njit


@njit
def select(samples, budget, enhanced=True):
    k = len(samples)
    seed = budget // (8 * k) if enhanced else 0
    exploration = budget // (2 * k)
    groups = min(3, int(np.log2(k + 1))) if enhanced else 1
    count = np.zeros(k, np.int64)
    averages = np.zeros(k)
    rank = np.arange(k)
    if seed:
        rank = np.argsort(np.array([-samples[i, :seed].sum() for i in range(k)]))
    cursor = 0
    scale = 2**groups - 1
    for r in range(groups):
        size = k * (2**r) // scale if r + 1 < groups else k - cursor
        n = exploration * scale // (groups * (2**r))
        for i in rank[cursor : cursor + size]:
            count[i] = n
            averages[i] = samples[i, seed : seed + n].mean()
        cursor += size
    for _ in range(int(count.sum()) + k * seed, budget):
        i = np.argmax(averages)
        averages[i] += (samples[i, seed + count[i]] - averages[i]) / (count[i] + 1)
        count[i] += 1
    return np.argmax(averages), count + seed
