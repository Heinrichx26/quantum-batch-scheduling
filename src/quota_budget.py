import numpy as np
from numba import njit

from quota_law import tail


@njit
def hull(cdf, lo, hi):
    n = len(lo)
    arcs = int((hi - lo).sum())
    lane = np.empty(arcs, np.int32)
    left = np.empty(arcs, np.int32)
    right = np.empty(arcs, np.int32)
    slope = np.empty(arcs)
    stack = np.empty(cdf.shape[1], np.int32)
    used = 0
    for i in range(n):
        m = 0
        f = cdf[i]
        for j in range(lo[i], hi[i] + 1):
            while m >= 2:
                a, b = stack[m - 2], stack[m - 1]
                if (f[b] - f[a]) * (j - b) > (f[j] - f[b]) * (b - a):
                    break
                m -= 1
            stack[m] = j
            m += 1
        for j in range(1, m):
            a, b = stack[j - 1], stack[j]
            inc = (f[b] - f[a]) / (b - a)
            if inc > 0.0:
                lane[used] = i
                left[used] = a
                right[used] = b
                slope[used] = inc
                used += 1
    return lane[:used], left[:used], right[:used], slope[:used]


@njit
def allocate(cdf, lo, hi, budget):
    work = lo.copy()
    left = budget - lo.sum()
    assert left >= 0
    lane, a, b, slopes = hull(cdf, lo, hi)
    gap = 0.0
    fractional = -1
    for j in np.argsort(-slopes):
        if left == 0:
            break
        i = lane[j]
        if work[i] != a[j]:
            continue
        if b[j] - a[j] <= left:
            left -= b[j] - a[j]
            work[i] = b[j]
        elif fractional < 0:
            fractional = i
            inside = work.copy()
            inside[i] += left
            gain = slopes[j] * left
            start = work.copy()
    if fractional >= 0:
        va = vb = 0.0
        for i in range(len(work)):
            va += cdf[i, work[i]] - cdf[i, start[i]]
            vb += cdf[i, inside[i]] - cdf[i, start[i]]
        if vb > va:
            work = inside
        gap = gain - max(va, vb)
    return work, gap


def curves(a, b, r, cap):
    # Include one extra support point so that P(T<=cap) does not absorb
    # failed requests at the cap. A hit on the final shot counts as a success.
    return 1.0 - tail(a, b, r, cap + 1)
