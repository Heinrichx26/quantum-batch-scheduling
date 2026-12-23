"""Value incoming credit by the historical cost of future deliveries."""
from functools import lru_cache
from itertools import product

import numpy as np
from numba import njit

from quota_recourse import records
from service_control import GOAL, UNIT, TICK, FEE
from service_frontier import minimum, prices


@lru_cache(None)
def thresholds(base, future):
    """Use only the training bank. Store one break point per attainable gain."""
    if not future:
        return np.empty(0, dtype=np.int64), 1
    hits = records(GOAL)[1]
    # Each of the 245 historical requests starts one cyclic suffix of batches of ten.
    ids = np.arange(10 * future)
    groups = np.split(ids, future)
    amounts = []
    for start in range(len(hits)):
        for times in hits[(start + ids) % len(hits)].T:
            release, costs = prices(times, base, groups)
            amounts.extend(minimum(release, costs, range(future))[1:])
    return np.sort(np.array(amounts, dtype=np.int64)), hits.size


@njit(cache=True)
def frontier(curves, capacity):
    """Conditional expected completions for every affordable total supplement."""
    n, width = curves.shape
    plan = np.zeros((n, capacity + 1), np.int32)
    best = np.zeros(capacity + 1)
    for i in range(n):
        previous = best
        best = previous + curves[i, 0]
        for k in range(1, min(capacity + 1, width)):
            if curves[i, k] <= curves[i, k-1]:
                continue
            for budget in range(k, capacity + 1):
                score = previous[budget-k] + curves[i, k]
                if score > best[budget]:
                    best[budget] = score
                    plan[i, budget] = k
    return best, plan


def allocate(curves, funds, breaks, count, tolerance=0.01, unit=UNIT*TICK):
    """Choose the least spend within tolerance of the best predicted total."""
    capacity = min(int(funds) // unit, len(curves) * (curves.shape[1]-1))
    assert capacity >= 0 and count > 0
    current, plan = frontier(curves, capacity)
    remaining = funds - np.arange(capacity + 1) * unit
    future = np.searchsorted(breaks, remaining, side='right') / count
    total = current + future
    best = total.max()
    budget = int(np.argmax(total >= best - tolerance))
    choice = np.zeros(len(curves), dtype=int)
    for i in reversed(range(len(curves))):
        choice[i] = plan[i, budget]
        budget -= choice[i]
    return choice, best


def verify(cases):
    rng = np.random.default_rng(20261223)
    error = 0.
    for _ in range(cases):
        n, width = rng.integers(1, 5), rng.integers(2, 7)
        curves = np.sort(rng.integers(0, 101, size=(n, width))/100, axis=1)
        funds = rng.integers(0, 3*n*width)
        points = np.sort(rng.integers(0, 3*n*width, size=10))
        choice, best = allocate(curves, funds, points, 7, unit=3)
        options = np.array(list(product(range(width), repeat=n)))
        options = options[options.sum(axis=1)*3 <= funds]
        scores = curves[np.arange(n), options].sum(1)
        scores += (points <= (funds - options.sum(axis=1)*3)[:, None]).sum(1)/7
        benefit = curves[np.arange(n), choice].sum() + (points <= funds-choice.sum()*3).sum()/7
        error = max(error, abs(best - scores.max()))
        assert benefit >= scores.max() - .0100000001 and error < 1e-10
        assert choice.sum() <= options[scores >= scores.max()-.0099999999].sum(axis=1).min()
    print('Exhaustive settlement checks', cases, 'maximum error', error)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('pilot','full'))
    verify(12 if parser.parse_args().stage == 'pilot' else 512)
    for h in (1, 2):
        points, count = thresholds(100000, h)
        print(h, 'historical completions at each amount',
              np.searchsorted(points, [0,FEE-1,FEE,2*FEE,5*FEE,10*FEE], side='right')/count)
