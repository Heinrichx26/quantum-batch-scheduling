"""Worst-case value of returned credit with a bonus for preserving the next fee.

At balance F, prepay each prefix or leave a potential release >= F. For
m>0 partial requests let q_i be their miss probabilities and S their sum.
A mandatory follow-up costs F if any misses. After that payment at least F
remains iff some partial request succeeds. Reward keeping that option by F.
The worst loss divided by F is max P(any miss) + P(all miss) - 1. For m=1
this is 2*q-1. For m>=2 it is min(S-1, min(q), (S-1)/(m-1)). Indeed for
intersection mass t, the largest union is min(1, S-(m-1)*t). Put all events
on a common set of size t, then consecutive arcs of lengths q_i-t on its
complement. At t=min(min(q), max(0,(S-1)/(m-1))) the residual intersection
is empty, and both bounds hold with equality. All prepayments earn F.

The three affine penalties permit exact optimization. For a sum penalty
sort private gains. For the smallest marginal penalty try one discounted
request as a witness and select the remaining largest gross returns. The
value is for mandatory settlement before discretionary supplements. When
the opening balance is between F and 2F this prices the conservative F case.
"""

from itertools import product

import numpy as np
from scipy.optimize import linprog

from quota_distinct import QUOTA
from quota_duration import FEE_US, FLAT


def optimize(options, fee):
    n = len(options)
    best, choice = float(fee), np.zeros(n, int)

    def individual(rate):
        scores = [gross - rate * miss for gross, miss in options]
        index = np.array([s.argmax() for s in scores])
        values = np.array([s[i] for s, i in zip(scores, index)])
        return index, values

    def consider(order, value):
        nonlocal best, choice
        if value > best:
            best, choice = value, order

    # Decision zero prepays. Positive indices refer to partial options.
    single, value = individual(2 * fee)
    item = value.argmax()
    pick = np.zeros(n, int)
    pick[item] = 1 + single[item]
    consider(pick, value[item] + fee)
    plain, gross = individual(0.0)
    witness, discounted = individual(fee)
    rank = np.argsort(-gross, kind="stable")
    for size in range(2, n + 1):
        for rate in (fee, fee / (size - 1)):
            index, value = individual(rate)
            take = np.argsort(-value, kind="stable")[:size]
            pick = np.zeros(n, int)
            pick[take] = 1 + index[take]
            consider(pick, rate + value[take].sum())
        for key in range(n):
            take = rank[rank != key][: size - 1]
            pick = np.zeros(n, int)
            pick[take] = 1 + plain[take]
            pick[key] = 1 + witness[key]
            consider(pick, discounted[key] + gross[take].sum())
    return choice, best


def renewal(law, base):
    minimum = min(25 * QUOTA, base // 2)
    amounts, options = [], []
    for times, weights in zip(law.times, law.weights):
        grid = np.unique(np.r_[minimum, times[times >= minimum]])
        grid = grid[(base - grid) * FLAT >= FEE_US]
        hit = ((times[:, None] <= grid) * weights[:, None]).sum(0).clip(0.0, 1.0)
        amounts.append(np.r_[base, grid])
        options.append(((base - grid) * FLAT * hit, 1.0 - hit))
    chosen, value = optimize(options, FEE_US)
    first = np.array([d[i] for d, i in zip(amounts, chosen)])
    assert ((first == base) | ((base - first) * FLAT >= FEE_US)).all()
    return dict(first=first, net_s=(value - FEE_US) / 1.0e6)


def exhaust(count):
    rng = np.random.default_rng(49045)
    records = []
    for case in range(count):
        n = int(rng.integers(1, 5))
        fee = float(rng.integers(1, 5))
        # Include mass points 0 and 1 and test arbitrary small order menus.
        options = []
        for _ in range(n):
            miss = np.sort(rng.integers(0, 9, 2) / 8.0)[::-1]
            release = np.sort(rng.uniform(fee, 6.0 * fee, 2))[::-1]
            options.append((release * (1.0 - miss), miss))
        chosen, score = optimize(options, fee)
        brute, selected, programs = fee, fee, 0
        for order in product(range(3), repeat=n):
            active = [(i, d - 1) for i, d in enumerate(order) if d]
            if not active:
                continue
            gross = sum(options[i][0][d] for i, d in active)
            misses = [options[i][1][d] for i, d in active]
            patterns = np.array(list(product([0.0, 1.0], repeat=len(active))))
            payoff = 1.0 - patterns.max(axis=1) - patterns.min(axis=1)
            constraint = np.column_stack([np.ones(len(patterns)), patterns]).T
            lp = linprog(payoff, A_eq=constraint, b_eq=np.r_[1.0, misses], method="highs")
            assert lp.success
            programs += 1
            exact = gross + fee * lp.fun
            brute = max(brute, exact)
            if np.array_equal(chosen, order):
                selected = exact
        error = max(abs(selected - score), abs(brute - score))
        assert error < 1.0e-8
        records.append(dict(case=case, n=n, fee=fee, programs=programs, error=error))
    return records
