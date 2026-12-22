"""Sparse delivery when observed historical support for a funded second look is low.

Use the original first order when it predicts enough net release to pay
for all further observation fees. With a smaller release, allow only the
single best potential donor to leave an open obligation. Favor a reliable
return by adding two nominal counting standard errors to its target time,
up to the latest probe able to repay the fee. Paid feedback funds all
supplements. The reserve and continuation comparisons use identical probes.
"""

from functools import lru_cache

import numpy as np

from quota_credit_value import distribute
from quota_duration import FEE_US, FLAT
from quota_recourse import observe
from quota_refund import empirical
from quota_reserve import TICK


def action(series, widths, base, target, law, hits, checked):
    n = len(series)
    latest = base - ((FEE_US + FLAT * TICK - 1) // (FLAT * TICK)) * TICK
    assert latest > 0 and (base - latest) * FLAT >= FEE_US
    first, net, _ = empirical(law.times, law.weights, base // 2, base, FLAT, FEE_US)
    if net < 2 * FEE_US:
        times = np.maximum(law.times, base // 2)
        gain = np.where(times <= latest, (base - times) * law.weights.cumsum(1), 0.0)
        i, j = np.unravel_index(gain.argmax(), gain.shape)
        first = np.full(n, base)
        if gain[i, j] > 0.0:
            margin = int(np.ceil(2 * times[i, j] / np.sqrt(target) / TICK)) * TICK
            first[i] = min(latest, times[i, j] + margin)
    fixed = int((hits <= base).sum())

    @lru_cache(None)
    def paid():
        return observe(series, base, first, target, True)

    @lru_cache(None)
    def decide(balance, mode, last, remaining):
        if balance < FEE_US or (first.min() == base and balance == FEE_US):
            return fixed, 0, 1
        state = paid()
        credit = balance + state.release * FLAT - (state.waves - 1) * FEE_US
        mandatory = bool(np.any(state.floor > state.paid))
        work = state.floor.copy()
        if state.active.any() and credit >= FEE_US + TICK * FLAT:
            work[state.active] += distribute(
                state.predictions,
                base,
                target,
                n,
                remaining,
                credit - FEE_US,
                credit - int(mandatory) * FEE_US,
                mode == "value",
            )
        calls = state.waves + int(np.any(work > state.paid))
        change = (base * n - int(work.sum())) * FLAT - (calls - 1) * FEE_US
        assert balance + change >= 0 and (work <= 2 * base).all()
        assert ((work >= base) | (work >= hits)).all()
        for wave in (first, state.paid - first, work - state.paid):
            assert wave.min() >= 0 and wave.sum() < 10_000_000 and wave @ widths <= 4_700_000_000
        for s, amount in zip(series, work):
            key = (s.molecule, base, target, int(amount))
            if key not in checked:
                before = s.delivered(base, target)
                assert np.array_equal(before, s.delivered(amount, target)[: len(before)])
                checked.add(key)
        return int((work >= hits).sum()), int(change), calls

    return decide
