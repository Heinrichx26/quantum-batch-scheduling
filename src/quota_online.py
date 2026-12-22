"""Interactive scheduler. Send back (distinct counts, singleton counts) per reply.

Only the current batch's declared sizes and its two counters enter the policy.
Each yield requests increments. The caller is responsible for maintaining the
cumulative counters and charging each nonempty wave as one launch.
"""

import numpy as np

from quota_carry import controller, paid_state
from quota_distinct import QUOTA
from quota_duration import FEE_US, FLAT
from quota_oacp_test import initial_offers
from quota_pooled_opening import opening
from quota_recourse import adjust_tolerance, forecast, revisit
from quota_renewal_value import renewal
from quota_reserve import TICK


def start_order(law, base, balance, remaining, capped):
    first, guarded, credible, value = initial_offers(law, base)
    if balance < FEE_US or (value <= 0.0 and balance <= (remaining + 1) * FEE_US):
        return None, 0
    if not remaining or balance >= 2 * FEE_US or value < FEE_US:
        return first, FEE_US
    if not credible:
        extra = opening(law, base) if capped else None
        if extra is None:
            return None, 0
        return extra["first"], FEE_US
    if capped:

        def release(size):
            p = (law.weights * (law.times <= size[:, None])).sum(axis=1)
            return ((base - size) * p).sum() * FLAT

        extra = renewal(law, base)
        if release(extra["first"]) - release(guarded) > FEE_US:
            return extra["first"], FEE_US
    return guarded, 2 * FEE_US


def schedule(features, base, balance, remaining, *, capped=False, clock=None):
    law = forecast(features, QUOTA)
    first, threshold = start_order(law, base, balance, remaining, capped)
    if first is None:
        yield np.full(len(features), base, dtype=int)
        return
    seen, singleton = yield first.copy()
    paid, waves = first, 1
    released = (base - first[seen >= QUOTA]).sum() * FLAT
    if released >= threshold:
        paid = revisit(first, base, QUOTA, seen, singleton + 0.5, first - singleton + 0.5)
        if np.any(paid > first):
            seen, singleton = yield paid - first
            waves += 1
    state = paid_state(base, paid, waves, seen, singleton + 0.5, paid - singleton + 0.5, QUOTA)
    adjust_tolerance(state, remaining + 1)
    dispatch, finish = controller(state)
    reserve = remaining * FEE_US
    if clock is not None:
        reserve = max(reserve, clock[state.jobs - 1])
    units, economical = dispatch(balance, "economy", False, reserve=reserve)
    work, _, _ = finish(units, economical)
    if units and remaining:
        f = state.predictions
        index = (work[state.active] - base) // TICK
        if (f[np.arange(len(index)), index] - f[:, 0]).sum() <= 0.05:
            work, _, _ = finish(0, True)
    if np.any(work > paid):
        yield work - paid
