import numpy as np

from quota_budget import hull


def least_work(cdf, lo, hi, tolerance):
    if not 0 <= tolerance <= 1:
        raise ValueError("Invalid batch risk tolerance")
    row = np.arange(len(lo))
    gap = (cdf[row, hi] - cdf[row, lo]).sum() - tolerance
    work = lo.copy()
    if gap <= 0:
        return work, float(work.sum())
    lane, a, b, slope = hull(cdf, lo, hi)
    for j in np.argsort(-slope):
        i = lane[j]
        assert work[i] == a[j]
        size = cdf[i, b[j]] - cdf[i, a[j]]
        if size < gap - 1e-12:
            gap -= size
            work[i] = b[j]
            continue
        lower = work.sum() + gap / slope[j]
        target = min(cdf[i, b[j]], cdf[i, a[j]] + gap)
        work[i] = a[j] + np.searchsorted(cdf[i, a[j] : b[j] + 1], target)
        assert lower <= work.sum() + 1e-5 and work[i] <= b[j]
        assert (cdf[row, hi] - cdf[row, work]).sum() <= tolerance + 1e-9
        return work, lower
    raise ArithmeticError("Incomplete concave envelope")
