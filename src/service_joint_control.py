"""Optimize the inspection and its contingent shortfall in the same decision."""
import numpy as np

from quota_refund import maximize
from service_control import UNIT, TICK, GOAL, menu, posteriors, settle
from service_continuation import allocate, thresholds
from service_joint import optimize, price


def order_menu(grid, probability, base):
    options, indices = [], []
    for ds, ps in zip(grid, probability):
        keep = np.r_[ds[1:] > ds[:-1], True] & (ds < base) & (ps > 0)
        orders = np.r_[base, ds[keep]]
        chance = np.r_[0., 1.-ps[keep]]
        releases = (base-orders)*UNIT/1e6
        options.append(list(zip(releases, chance)))
        indices.append(orders)
    return options, indices


def first_order(law, base, balance, future, fee, penalty):
    grid, probability = menu(law, base, min(50000, base//2))
    if balance >= (future+1)*fee or penalty == 0:
        orders, value, _ = maximize(grid, probability, base, UNIT, fee)
        return orders, value
    options, indices = order_menu(grid, probability, base)
    cushion = (balance-future*fee)/1e6
    selected, score, _ = optimize(options, fee/1e6, price(penalty, cushion))
    orders = np.array([ds[j] for ds,j in zip(indices, selected)])
    baseline = min(0., penalty*cushion)
    return orders, (score-baseline)*1e6


def purchases(law, base, balance, future, method, fee, reserve=None, nominal=None, opening=None):
    full = np.full(len(law.times), base, int)
    if balance < fee:
        yield full
        return
    if opening is not None:
        first, value = opening
    elif method.startswith('joint'):
        penalty = 0. if method in ('joint_no_risk','joint_recourse_zero') else base*UNIT/fee
        first, value = first_order(law, base, balance, future, fee, penalty)
    else:
        first, gross, value = nominal
        if balance >= 2*fee and gross >= 2*fee:
            first = np.minimum(first, base//(4*TICK)*TICK)
        if value <= 1e-8 and balance > (future+1)*fee:
            first = np.full_like(full, min(50000, base//2))
            value = 1.
    if value <= 1e-7:
        if method not in ('joint_recourse','joint_recourse_one','joint_recourse_now','joint_recourse_zero'):
            yield full
            return
        first = full
    paid = first.copy()
    seen, single = yield paid.copy()
    waves = 1
    live, final, inspection, grid = posteriors(paid, seen, single, base)
    release = (base-paid[seen >= GOAL]).sum()*UNIT
    room = balance+release-fee
    if len(live) and room >= fee:
        order, benefit, _ = maximize(grid, inspection, base, UNIT, fee)
        if benefit > 1e-7 and (order > paid[live]).any():
            increments = np.zeros_like(paid)
            increments[live] = order-paid[live]
            paid += increments
            seen, single = yield increments
            live, final, _, _ = posteriors(paid, seen, single, base)
            waves += 1
    floor = np.where(seen >= GOAL, paid, base)
    funds = balance+(base-floor).sum()*UNIT-waves*fee
    if not len(live):
        return
    assert funds >= 0
    if method == 'joint':
        units = max(0, int(funds)-future*fee)//(TICK*UNIT)
        order = settle(final, units, future)
    else:
        horizon = 0 if method in ('instant', 'joint_myopic','joint_recourse_now') else future
        breaks, count = thresholds(base, horizon)
        if method in ('joint_one_fee','joint_all_fees','joint_recourse_one'):
            hold = horizon if method == 'joint_all_fees' else min(1,horizon)
            funds = max(0, funds-hold*fee)
            breaks, count = thresholds(base, 0)
        elif method == 'joint_fee_only':
            breaks = breaks[breaks == fee]
        elif method == 'joint_no_jump':
            breaks = breaks[breaks != fee]
        order, score = allocate(final, funds, breaks, count)
        if method.startswith('joint_recourse') and (paid >= floor).all():
            keep = np.searchsorted(breaks, funds+fee, side='right')/count
            if score <= final[:,0].sum() + keep + .01:
                return
    floor[live] += TICK*order
    if (floor > paid).any():
        yield floor-paid
