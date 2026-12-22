import numpy as np
from numba import njit


@njit
def prune(cost, loads, fees):
    c = cost.copy()
    n, m = cost.shape
    k = len(fees)
    rounds = 0
    while True:
        lo, hi = np.ones((n, k)), np.zeros((n, k))
        for i in range(n):
            for j in range(m):
                if np.isfinite(c[i, j]):
                    for g in range(k):
                        lo[i, g] = min(lo[i, g], loads[i, j, g])
                        hi[i, g] = max(hi[i, g], loads[i, j, g])
        upper = np.ones((n, k))
        lower = np.ones((n, k))
        for g in range(k):
            a, b = fees[g], fees[g]
            for i in range(n):
                lower[i, g], upper[i, g] = a, b
                a *= 1.0 - hi[i, g]
                b *= 1.0 - lo[i, g]
            a, b = 1.0, 1.0
            for i in range(n - 1, -1, -1):
                lower[i, g] *= a
                upper[i, g] *= b
                a *= 1.0 - hi[i, g]
                b *= 1.0 - lo[i, g]
        deleted = 0
        for i in range(n):
            options = np.flatnonzero(np.isfinite(c[i]))
            order = options[np.argsort(c[i, options])]
            for j in options:
                for h in order:
                    if h == j or not np.isfinite(c[i, h]):
                        continue
                    diff = c[i, h] - c[i, j]
                    for g in range(k):
                        change = loads[i, h, g] - loads[i, j, g]
                        diff += change * (upper[i, g] if change > 0.0 else lower[i, g])
                    if diff < -1.0e-11:
                        c[i, j] = np.inf
                        deleted += 1
                        break
        if deleted == 0:
            return c, rounds
        rounds += 1
