"""A chance constraint for paying the next launch from several possible returns.

Keep the original guarded opening whenever one historical quantile suffices.
Otherwise, forecast independent hits for planning this fallback. The event
that one individual release covers the fee has modeled probability at least
5/6 iff the product of miss probabilities is at most 1/6. For a given miss
product keep the largest expected total release. A state with higher miss
product and lower gain stays dominated after every common continuation.
Only observed releases pay for optional work, even if all forecasts fail.
"""

from itertools import product

import numpy as np

from quota_distinct import QUOTA
from quota_duration import FEE_US, FLAT
from quota_oacp_test import initial_offers


def constrained(options, limit):
    failure = np.ones(1)
    gain = np.zeros(1)
    selected = np.empty((1, 0), dtype=int)
    for amounts, miss, refund in options:
        new_risk = (failure[:, None] * miss).ravel()
        new_gain = (gain[:, None] + refund).ravel()
        order = np.lexsort((-new_gain, new_risk))
        maxima = np.maximum.accumulate(new_gain[order])
        keep = order[np.r_[True, np.diff(maxima) > 0]]
        previous, decision = np.divmod(keep, len(amounts))
        selected = np.column_stack([selected[previous], amounts[decision]])
        failure, gain = new_risk[keep], new_gain[keep]
    position = failure.searchsorted(limit, side="right") - 1
    if position < 0:
        return None
    return selected[position], gain[position], failure[position]


def opening(law, base):
    _, _, credible, value = initial_offers(law, base)
    if credible or value < FEE_US:
        return None
    minimum = min(25 * QUOTA, base // 2)
    options = []
    for times, weights in zip(law.times, law.weights):
        amounts = np.unique(np.r_[minimum, times.clip(minimum, base), base])
        probability = ((times[:, None] <= amounts) * weights[:, None]).sum(0).clip(0.0, 1.0)
        saved = (base - amounts) * FLAT
        miss = np.where(saved >= FEE_US, 1.0 - probability, 1.0)
        options.append((amounts, miss, saved * probability))
    plan = constrained(options, 1 / 6)
    if plan is None or plan[1] < 2 * FEE_US:
        return None
    first, gross, risk = plan
    return dict(first=first, net_s=(gross - FEE_US) / 1.0e6, risk=risk)


def check(count):
    rng = np.random.default_rng(28416)
    for _ in range(count):
        n, m = rng.integers([1, 2], [6, 7])
        p = np.sort(rng.random((n, m)), axis=1)
        saved = np.tile(np.arange(m - 1, -1, -1), (n, 1))
        miss = np.where(saved >= 2, 1.0 - p, 1.0)
        gain = saved * p
        limit = rng.random()
        plan = constrained([(np.arange(m), a, b) for a, b in zip(miss, gain)], limit)
        grid = np.array(list(product(range(m), repeat=n)))
        allow = np.prod(miss[np.arange(n), grid], axis=1) <= limit
        if not allow.any():
            assert plan is None
            continue
        decision, value, risk = plan
        assert risk <= limit and np.prod(miss[np.arange(n), decision]) <= limit
        oracle = gain[np.arange(n), grid[allow]].sum(1).max()
        assert abs(oracle - value) < 1.0e-9
        assert abs(value - gain[np.arange(n), decision].sum()) < 1.0e-9
