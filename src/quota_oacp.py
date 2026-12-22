"""Yang et al. (2024), DOI 10.1145/3639030, Algorithm 1, scalar OACP.

This is a transfer to the optional purchase decision. Required work and
feedback fees are settled by the common service layer before this decision.
Resources are expressed in units of cB. The only optional fixed fee is paid
when the request floors have already been settled. Mirror descent uses the
quadratic reference function. A second comparator repairs unaffordable
proposals with the shared resource-constrained solver. The paper's price
update is retained, without assuming its continuous utility guarantee.
"""

import numpy as np

from quota_budget import allocate


def proposal(values, price, step, start):
    # The opening charge is shared. Solve the positive-volume alternative
    # separately and compare to zero. No unused capacity enters this choice.
    width = values.shape[1]
    chosen = np.argmax(values - price * step * np.arange(width), axis=1)
    cost = chosen.sum() * step + start
    quality = (values[np.arange(len(values)), chosen] - values[:, 0]).sum()
    if quality <= price * cost + 1.0e-12:
        chosen.fill(0)
    return chosen


def decision(values, balance, price, rho, rate, step, start, repair):
    order = proposal(values, price, step, start)
    cost = int(order.sum()) * step + start * int(order.any())
    rejected = cost > balance
    if rejected:
        if not repair:
            # Algorithm 1 lines 7-9: both allocation and gradient are zero.
            return np.zeros(len(order), int), price, True
        units = max(0, (balance - start) // step)
        zero = np.zeros(len(order), int)
        if units > 0:
            width = min(int(order.max()), units)
            table = values[:, : width + 1] - price * step * np.arange(width + 1)
            order, gap = allocate(table, zero, np.minimum(order, width), units)
            assert -1.0e-7 <= gap <= 1.000001
            gain = (table[np.arange(len(order)), order] - table[:, 0]).sum()
            if gain <= price * start + 1.0e-12:
                order = zero
        else:
            order = zero
        cost = int(order.sum()) * step + start * int(order.any())
    assert cost <= balance
    return order, max(0.0, price + rate * (cost - rho)), rejected
