from functools import lru_cache
from itertools import combinations, product
from math import comb

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from quota_audit import close


@lru_cache(None)
def losses(base, goal):
    assert 1 <= goal <= base
    remaining = np.arange(base, goal - 1, -1, dtype=float)
    loss = np.ones(base + 1)
    loss[0] = 0.0
    loss[1 : len(remaining) + 1] = 1.0 - np.cumprod((remaining - goal) / remaining)
    return loss


def frontier(hit, base, goal, bonus):
    n = len(hit)
    loss = losses(base, goal)
    ordered = np.sort(hit[hit <= 2 * base])
    baseline = np.count_nonzero(ordered <= base)
    # For k >= baseline the capacities below B consist of n-k full limits
    # and these same early completion margins sorted in descending order.
    early = base - ordered[:baseline]
    shortfall = np.r_[0, ordered[baseline:] - base].cumsum()
    risks = []
    for k, cost in enumerate(shortfall, start=baseline):
        amount = max(0, cost - bonus)
        if amount > (n - k) * base + early.sum():
            break
        caps = np.r_[np.full(n - k, base, dtype=int), early]
        cuts = np.minimum(caps, np.maximum(0, amount - (caps.cumsum() - caps)))
        assert cuts.sum() == amount
        risks.append(loss[cuts].sum() / n)
    return np.array(risks), np.arange(baseline, baseline + len(risks))


def mixture(cost, reward, budget):
    # An extreme point is a single policy or a segment straddling the limit.
    low = np.flatnonzero(cost <= budget)
    high = np.flatnonzero(cost > budget)
    value = float(reward[low].max())
    if not high.size:
        return value
    weight = (budget - cost[low, None]) / (cost[high] - cost[low, None])
    paired = reward[low, None] + weight * (reward[high] - reward[low, None])
    return max(value, float(paired.max()))


def test(pilot):
    # The worst population contains exactly Q distinct singleton hits.
    for base in range(1, 9):
        for goal in range(1, base + 1):
            exact = [1.0 - comb(base - d, goal) / comb(base, goal) for d in range(base + 1)]
            close(losses(base, goal), exact)
    rng = np.random.default_rng(471126)
    rows = []
    for n, base in [(2, 2)] if pilot else [(2, 3), (3, 2), (3, 3)]:
        orders = np.array(list(product(range(2 * base + 1), repeat=n)))
        for goal in range(1, base + 1):
            for bonus in [0, 1, base]:
                pool = orders[orders.sum(1) <= n * base + bonus]
                loss = losses(base, goal)[np.maximum(base - pool, 0)].mean(1)
                for hits in combinations(range(goal, 2 * base + n + 1), n):
                    # Enumerate unordered hitting vectors with repetitions.
                    hit = np.array(hits) - np.arange(n)
                    filled = (pool >= hit).sum(1)
                    risk, count = frontier(hit, base, goal, bonus)
                    assert count[-1] == filled.max()
                    brute = [loss[filled >= k].min() for k in count]
                    close(risk, brute)
                    budget = rng.uniform(0.0, 1.0)
                    lp = linprog(
                        -filled,
                        A_ub=loss[None, :],
                        b_ub=[budget],
                        A_eq=np.ones((1, len(pool))),
                        b_eq=[1.0],
                        method="highs",
                    )
                    assert lp.success
                    error = abs(mixture(risk, count, budget) + lp.fun)
                    assert error < 1.0e-8
                    rows.append(
                        dict(
                            n=n,
                            base=base,
                            goal=goal,
                            bonus=bonus,
                            orders=len(pool),
                            targets=len(count),
                            error=error,
                        )
                    )
    return pd.DataFrame(rows)


def common_budget(frontiers, target):
    # Each batch chooses its own lottery under the same mean risk limit.
    # Minimize that limit subject to an aggregate completion target.
    batch = np.repeat(np.arange(len(frontiers)), [len(r) for r, _ in frontiers])
    risk = np.concatenate([r for r, _ in frontiers])
    count = np.concatenate([k for _, k in frontiers])
    match = np.arange(len(frontiers))[:, None] == batch
    bounds = np.column_stack([match * risk, -np.ones(len(match))])
    requirements = np.vstack([bounds, np.r_[-count, 0.0]])
    lp = linprog(
        np.r_[np.zeros(len(count)), 1.0],
        A_ub=requirements,
        b_ub=np.r_[np.zeros(len(match)), -target],
        A_eq=np.column_stack([match, np.zeros(len(match))]),
        b_eq=np.ones(len(match)),
        method="highs",
    )
    assert lp.success
    value = sum(mixture(r, k, lp.fun) for r, k in frontiers)
    assert abs(value - target) < 1.0e-6
    return lp.fun
