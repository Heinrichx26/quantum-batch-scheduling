"""Exact distributionally robust credit reservation for a paid inspection.

All releases are measured in integral work units. The agreement is checked
separately, on the actual execution, even when the forecasts are wrong.
"""
from itertools import product

import numpy as np
from numba import njit
from scipy.optimize import linprog


@njit
def backed(releases, success, need, weight):
    """Maximize mean return plus weight times worst expected capped return."""
    n, width = releases.shape
    values = np.zeros(need+1)
    previous = np.zeros((n,need+1),np.int64)
    selected = np.zeros((n,need+1),np.int64)
    for i in range(n):
        next_values = np.empty(need+1)
        for claim in range(need+1):
            local = -1.
            best = 0
            for j in range(width):
                amount = releases[i,j]
                if amount < claim:
                    continue
                candidate = success[i,j]*(amount + weight*claim)
                if candidate > local:
                    local, best = candidate, j
            if local < 0.:
                break
            for available in range(claim,need+1):
                total = values[available-claim]+local
                if claim == 0 or total > next_values[available]:
                    next_values[available] = total
                    previous[i,available] = available-claim
                    selected[i,available] = best
        values = next_values
    choices = np.empty(n,np.int64)
    state = need
    for i in range(n-1,-1,-1):
        choices[i] = selected[i,state]
        state = previous[i,state]
    return choices, values[need]


def inspect(grid, probabilities, base, tick, fee, balance, future, weight=1.):
    # Round up once so the planning target is a whole number of work units.
    need = max(0, (future+1)*fee - balance)
    need = (need+tick-1)//tick if weight else 0
    releases = (base-grid)//tick
    assert (grid+releases*tick==base).all() and releases.min() >= 0
    selected, value = backed(releases, probabilities, need, weight)
    rows = np.arange(len(grid))
    amount = grid[rows,selected]
    gross = float(np.dot(base-amount, probabilities[rows,selected]))
    # Spending the fee to inspect reduces the initial reserve by at most one fee.
    penalty = fee+weight*min(fee,need*tick)
    return amount, gross, value*tick-penalty


def verify(count):
    rng = np.random.default_rng(960132)
    gap = 0.
    for k in range(count):
        n = rng.integers(1,5)
        amounts = np.sort(rng.integers(0,10,(n,3)),axis=1)[:,::-1].copy()
        probs = np.sort(rng.integers(0,11,(n,3))/10,axis=1)
        need = int(rng.integers(0,14))
        weight = float(rng.integers(0,8))/2
        choice,value = backed(amounts,probs,need,weight)
        outcomes = np.asarray(list(product([0.,1.],repeat=n)))
        constraints = np.vstack((np.ones(len(outcomes)),outcomes.T))
        best = -1.
        for order in product(range(3),repeat=n):
            a = amounts[np.arange(n),order]
            p = probs[np.arange(n),order]
            total = outcomes@a
            result = linprog(total+weight*np.minimum(total,need), A_eq=constraints, b_eq=np.r_[1.,p])
            assert result.success
            best = max(best, result.fun)
            if np.array_equal(order, choice):
                gap = max(gap, abs(result.fun-value))
        gap = max(gap, abs(best-value))
        assert gap<1.e-8
    print('Joint-law and order enumeration', count, 'maximum error', gap)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['pilot','full'])
    verify(5 if parser.parse_args().stage=='pilot' else 512)
