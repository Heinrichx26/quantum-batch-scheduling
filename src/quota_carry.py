"""One instance, sequential arrivals, fixed service at each arrival plus one initial fee.

Each completed batch retires before the next starts. No credit can be
advanced from a later grant. Each job still has its own size limit. Policies
see only the current balance, a last-arrival flag and paid observations.
Resources are accounted in integer microseconds. A scenario with identical
incoming balance and last-arrival flag reuses the same decision.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from quota_budget import allocate, curves
from quota_distinct import QUOTA
from quota_duration import FEE_US, FLAT
from quota_reserve import TICK, first_stages
from quota_sufficient import least_work
from quota_trigger_study import checkpoint, starts


@dataclass
class Observation:
    base: int
    paid: np.ndarray
    floor: np.ndarray
    waves: int
    active: np.ndarray
    predictions: np.ndarray
    economical: np.ndarray

    @property
    def release(self):
        return int((self.base - self.floor).sum())

    @property
    def jobs(self):
        return self.waves + int(self.active.any())


def observe(series, source, base, first="screened"):
    if first == "screened":
        start = starts(source, base, FLAT)["screened"]
        paid, waves, seen, a, b = checkpoint(series, base, FLAT, start, True)
    else:
        fraction, rule = first
        paid, waves, seen, a, b, _ = first_stages(
            series, base, base * fraction // 100, FEE_US / 1e6, rule
        )
    return paid_state(base, paid, waves, seen, a, b)


def paid_state(base, paid, waves, seen, a, b, target=QUOTA):
    active = seen < target
    floor = np.where(active, base, paid)
    width = base // TICK
    if active.any():
        mandatory = base - paid[active]
        assert (mandatory % TICK == 0).all()
        f = curves(a[active], b[active], target - seen[active], mandatory + base)
        indices = mandatory[:, None] + np.arange(width + 1) * TICK
        table = f[np.arange(len(mandatory))[:, None], indices]
        low = np.zeros(len(table), int)
        economical, _ = least_work(table, low, low + width, 0.05)
    else:
        table = np.empty((0, width + 1))
        economical = np.zeros(0, int)
    return Observation(base, paid, floor, waves, active, table, economical)


def controller(obs, tick=TICK, *, lower=FLAT, upper=FLAT, fee=FEE_US):
    """Charge each supplement at the upper price and each release at the lower.

    With a price interval, change is a guaranteed balance increment relative
    to the original grant. A point price gives the ordinary account balance.
    """
    assert tick > 0 and obs.base % tick == 0 and 0 < lower <= upper and fee >= 0
    # Capacity beyond all mandatory floors. An unfinished call is reserved
    # even if the final allocator chooses no supplements.
    release = obs.release * lower
    additional = (obs.jobs - 1) * fee
    grid_price = upper * tick
    per_job = 9999999 - int((obs.floor - obs.paid).sum())
    assert per_job >= 0 and release + fee >= additional
    width = obs.base // tick
    assert obs.predictions.shape[1] == width + 1
    low = np.zeros(len(obs.predictions), int)
    # At this capacity every curve is at its maximum. Later states share it.
    saturation = int(obs.predictions.argmax(1).sum())

    @lru_cache(None)
    def solve(units, economy):
        if units == 0 or not len(low):
            extra = low
        elif economy and obs.economical.sum() <= units:
            extra = obs.economical
        else:
            high = min(width, units)
            extra, gap = allocate(obs.predictions[:, : high + 1], low, low + high, units)
            assert -1e-6 <= gap <= 1.000001
        assert extra.sum() <= units and (extra <= width).all()
        work = obs.floor.copy()
        work[obs.active] += extra * tick
        calls = obs.waves + int((work > obs.paid).any())
        assert (work - obs.paid).sum() < 10000000
        change = release - grid_price * int(extra.sum()) - (calls - 1) * fee
        return work, calls, change

    def dispatch(balance, mode, last, *, reserve=fee, periods=1):
        if balance < fee:
            return None
        liquid = min(balance, fee) if mode == "ring" else balance
        available = liquid + release - additional
        if mode == "pace":
            available //= periods
        elif mode not in ("drain", "spend") and not last:
            available = max(0, available - reserve)
        units = min(available // grid_price, per_job // tick, saturation)
        economy = mode in ("economy", "spend")
        if economy and obs.economical.sum() <= units:
            units = obs.economical.sum()
        return int(units), economy

    return dispatch, solve
