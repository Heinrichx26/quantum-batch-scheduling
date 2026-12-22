from functools import lru_cache

import numpy as np
from numba import njit

from quota_duration import FEE_US, FLAT
from quota_initial_balance import frontier
from quota_recourse import records
from quota_reserve import TICK


@lru_cache(None)
def bank(base, target, size, horizon):
    if horizon == 0:
        return np.empty(0, np.int64), 1
    _, hits = records(target)
    # Consecutive, disjoint, size-matched historical batches. For a suffix
    # use each possible starting batch, wrapping around in archive order.
    batches = np.array_split(hits, round(len(hits) / size))
    thresholds = []
    for j in range(hits.shape[1]):
        costs, releases = [], []
        for block in batches:
            t = block[:, j]
            gap = np.sort(t[(t > base) & (t <= 2 * base)] - base) * FLAT
            costs.append(np.r_[0, gap.cumsum()])
            releases.append(int(np.maximum(base - t, 0).sum()) * FLAT)
        for i in range(len(batches)):
            order = (i + np.arange(horizon)) % len(batches)
            need = frontier(order, costs, releases)[1:]
            thresholds.extend(np.maximum(need, FEE_US))
    return np.sort(np.asarray(thresholds, np.int64)), len(batches) * hits.shape[1]


@njit
def settlement(values, future, carry, tolerance):
    # Exact units spent. The outside option may save the entire follow-up.
    n, width = values.shape
    budget = len(future) - 1
    current = np.full(budget + 1, -np.inf)
    current[0] = 0.0
    choices = np.zeros((n, budget + 1), np.int64)
    for i in range(n):
        updated = np.full(budget + 1, -np.inf)
        for units in range(budget + 1):
            for k in range(min(width, units + 1)):
                gain = current[units - k] + values[i, k] - values[i, 0]
                if gain > updated[units]:
                    choices[i, units] = k
                    updated[units] = gain
        current = updated
    current += future
    current[0] = carry
    opt = current.max()
    total = np.flatnonzero(current >= opt - tolerance)[0]
    selected = current[total]
    plan = np.empty(n, np.int64)
    for i in range(n - 1, -1, -1):
        plan[i] = choices[i, total]
        total -= plan[i]
    assert total == 0
    return plan, opt, selected


def distribute(predictions, base, target, size, horizon, available, unspent, value):
    step = TICK * FLAT
    n = len(predictions)
    limit = min(available // step, n * (base // TICK))
    options = available - step * np.arange(limit + 1)
    if value:
        thresholds, count = bank(base, target, size, horizon)
        future = np.searchsorted(thresholds, options, side="right") / count
        carry = thresholds.searchsorted(unspent, side="right") / count
    else:
        limit = max(0, min(limit, (available - horizon * FEE_US) // step))
        future = np.zeros(limit + 1)
        carry = 0.0
    tolerance = 0.05 / (max(n, 1) * (horizon + 1))
    plan, optimum, score = settlement(predictions, future, carry, tolerance)
    assert optimum - score <= tolerance + 1.0e-10 and plan.sum() <= limit
    reserve = unspent if not plan.sum() else options[plan.sum()]
    if value:
        continuation = thresholds.searchsorted(reserve, side="right") / count
        contribution = (predictions[np.arange(n), plan] - predictions[:, 0]).sum()
        assert abs(score - continuation - contribution) < 1.0e-8
    return plan * TICK
