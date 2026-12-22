"""Opening decisions under independent request outcomes for two solver transfers.

The menu is the union of all empirical jump locations and endpoints. For
release R and probability p of avoiding a mandatory second wave, minimize
sum(c*B - R_i) + F*(1 - product p_i). Costs are in seconds. Full prepayment
always avoids a mandatory follow-up. All search kernels are external to this
adapter. An independent branch-and-bound check uses the full menu.
"""

from types import SimpleNamespace

import numpy as np

from audit_cabs import run
from audit_search import optimize, score
from prefix_anneal import exchange
from prefix_policies import reduce_options
from quota_distinct import QUOTA
from quota_duration import FEE_US, FLAT


def solve(law, base, seed):
    n = len(law.times)
    lower = min(base // 2, 25 * QUOTA)
    grid = np.unique(np.r_[lower, np.clip(law.times.ravel(), lower, base), base])
    mass = ((law.times[:, :, None] <= grid) * law.weights[:, :, None]).sum(1).clip(0.0, 1.0)
    mass[:, -1] = 1.0
    charge = np.array([FEE_US / 1.0e6])
    cost = FLAT / 1.0e6 * (base - (base - grid) * mass)
    load = (1.0 - mass)[:, :, None]
    allowed = np.ones(len(grid), bool)
    keep, epsilon = reduce_options(cost, load, charge, allowed)
    table = SimpleNamespace(price=np.where(keep, cost, np.inf), load=load)
    exact, proven, expanded = run(table, charge, limit=3.0)
    assert exact is not None
    expected = score(cost, load, charge, exact)
    lower_bound, upper_bound, _, _, _ = optimize(cost, load, charge, allowed, 200000)
    assert upper_bound - lower_bound < 1.0e-7 and abs(expected - upper_bound) < epsilon + 1.0e-7
    # Include marginal-fee solutions, full prepayment and stochastic starts.
    rng = np.random.default_rng(seed)
    initials = [
        (cost + fraction * charge[0] * load[:, :, 0]).argmin(1)
        for fraction in (0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0)
    ]
    initials.append(np.full(n, len(grid) - 1))
    initials.extend([rng.integers(0, len(grid), n) for _ in range(12)])
    candidates = [exchange(cost, load, charge, start, seed + i) for i, start in enumerate(initials)]
    value, annealed = min(candidates, key=lambda pair: pair[0])
    assert value >= upper_bound - 1.0e-7 and value <= n * FLAT * base / 1.0e6 + 1.0e-7
    rows = []
    for label, plan, objective in [("CABS", exact, expected), ("ISA", annealed, value)]:
        release = n * FLAT * base / 1.0e6 - objective
        rows.append(
            dict(
                method=label,
                first=grid[plan],
                options=len(grid),
                net_s=release,
                loss_s=max(0.0, objective - upper_bound),
                solver_proof=bool(proven) if label == "CABS" else None,
                expanded=expanded if label == "CABS" else None,
            )
        )
    return rows
