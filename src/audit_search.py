import numpy as np
from numba import njit


@njit
def score(cost, load, weights, plan):
    unpaid = weights.copy()
    paid = 0.0
    for i, j in enumerate(plan):
        paid += cost[i, j]
        for k in range(len(weights)):
            unpaid[k] *= 1.0 - load[i, j, k]
    return paid + weights.sum() - unpaid.sum()


@njit
def sweep(cost, load, weights, indices, num, plan):
    """Minimize all private audit sizes and reservations of one request at a time."""
    n = len(plan)
    w = len(weights)
    suffix = np.ones((n + 1, w))
    for iteration in range(64):
        changed = False
        for i in range(n - 1, -1, -1):
            for k in range(w):
                suffix[i, k] = suffix[i + 1, k] * (1.0 - load[i, plan[i], k])
        prefix = weights.copy()
        price = np.empty(w)
        for i in range(n):
            for k in range(w):
                price[k] = prefix[k] * suffix[i + 1, k]
            best = np.inf
            pick = plan[i]
            for r in range(num[i]):
                j = indices[i, r]
                value = cost[i, j]
                for k in range(w):
                    value += price[k] * load[i, j, k]
                if value < best - 1.0e-13:
                    best, pick = value, j
            if pick != plan[i]:
                plan[i] = pick
                changed = True
            for k in range(w):
                prefix[k] *= 1.0 - load[i, pick, k]
        if not changed:
            break
    return score(cost, load, weights, plan)


@njit
def bound(cost, load, weights, indices, num, values, minimum, proposal, conditional):
    n, w = len(num), len(weights)
    lo = np.ones((n, w))
    hi = np.zeros((n, w))
    for i in range(n):
        for r in range(num[i]):
            j = indices[i, r]
            for k in range(w):
                y = load[i, j, k]
                lo[i, k] = min(lo[i, k], y)
                hi[i, k] = max(hi[i, k], y)
    price = np.zeros((n, w))
    # A second lower bound charges the entire marginal cost to one fixed row.
    # Other requests pay their cheapest private costs and minimum activations.
    cheapest = np.full(n, np.inf)
    marginal = np.empty((n, w))
    for i in range(n):
        for r in range(num[i]):
            cheapest[i] = min(cheapest[i], cost[i, indices[i, r]])
    fixed = weights.sum()
    for k in range(w):
        forward = reverse = 1.0
        first = np.empty(n)
        second = np.empty(n)
        for i in range(n):
            first[i], second[i] = forward, reverse
            forward *= 1.0 - hi[i, k]
            reverse *= 1.0 - lo[i, k]
        fixed -= weights[k] * reverse
        forward = reverse = 1.0
        for i in range(n - 1, -1, -1):
            marginal[i, k] = weights[k] * second[i] * forward
            price[i, k] = weights[k] * 0.5 * (first[i] * forward + second[i] * reverse)
            forward *= 1.0 - lo[i, k]
            reverse *= 1.0 - hi[i, k]
    lower = fixed
    private = cheapest.sum() + fixed
    for i in range(n):
        best = np.inf
        for r in range(num[i]):
            j = indices[i, r]
            v = cost[i, j]
            single = private - cheapest[i] + v
            for k in range(w):
                residual = load[i, j, k] - lo[i, k]
                v += price[i, k] * residual
                single += marginal[i, k] * residual
            conditional[i, j] = single
            if v < best:
                best = v
                proposal[i] = j
            values[i, j] = v
        minimum[i] = best
        lower += best
    return lower


@njit
def search(cost, load, weights, indices, num, solution, best, counters, limit):
    counters[0] += 1
    n = len(num)
    trial = np.empty(n, np.int64)
    minimum = np.empty(n)
    values = np.empty_like(cost)
    conditional = np.empty_like(cost)
    while True:
        low = bound(cost, load, weights, indices, num, values, minimum, trial, conditional)
        if low >= best - 1.0e-10:
            return best, best
        candidate = sweep(cost, load, weights, indices, num, trial)
        if candidate < best:
            best = candidate
            solution[:] = trial
        if best - low <= 1.0e-10:
            return best, best
        changed = False
        branch = -1
        for i in range(n):
            count = 0
            for r in range(num[i]):
                j = indices[i, r]
                if max(conditional[i, j], low + values[i, j] - minimum[i]) < best - 1.0e-10:
                    indices[i, count] = j
                    count += 1
            if count == 0:
                return best, best
            if count < num[i]:
                counters[1] += num[i] - count
                changed = True
                num[i] = count
            if count > 1 and (branch < 0 or count < num[branch]):
                branch = i
        if not changed:
            break
    if branch < 0:
        return best, best
    if counters[0] >= limit:
        return low, best
    subtree = best
    order = np.argsort(values[branch, indices[branch, : num[branch]]])
    for r in order:
        j = indices[branch, r]
        if low + values[branch, j] - minimum[branch] >= best - 1.0e-10:
            continue
        if counters[0] >= limit:
            return min(low, subtree, best), best
        child = indices.copy()
        child[branch, 0] = j
        size = num.copy()
        size[branch] = 1
        lb, best = search(cost, load, weights, child, size, solution, best, counters, limit)
        subtree = min(subtree, lb)
    return min(subtree, best), best


@njit
def optimize(cost, load, weights, allowed, limit):
    n, m = cost.shape
    indices = np.zeros((n, m), np.int64)
    num = np.zeros(n, np.int64)
    plan = np.zeros(n, np.int64)
    for i in range(n):
        least = np.inf
        for j in range(m):
            if np.isfinite(cost[i, j]) and allowed[j]:
                indices[i, num[i]] = j
                num[i] += 1
                if cost[i, j] < least:
                    least, plan[i] = cost[i, j], j
        assert num[i] > 0
    best = sweep(cost, load, weights, indices, num, plan)
    shortcut = plan.copy()
    # A fully charged launch and a pooled launch give different local optima.
    # Start from both, then refine with each device's residual setup price.
    for fraction in (1.0, 0.25):
        trial = np.zeros(n, np.int64)
        for i in range(n):
            least = np.inf
            for r in range(num[i]):
                j = indices[i, r]
                value = cost[i, j]
                for k in range(len(weights)):
                    value += fraction * weights[k] * load[i, j, k]
                if value < least:
                    least, trial[i] = value, j
        upper = sweep(cost, load, weights, indices, num, trial)
        if upper < best:
            best = upper
            plan[:] = trial
    counters = np.zeros(2, np.int64)
    low, best = search(cost, load, weights, indices, num, plan, best, counters, limit)
    return low, best, plan, counters, shortcut
