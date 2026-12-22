import numpy as np
from numba import njit


@njit
def needed(cost, release, fee, after):
    final = after + cost
    repeated = max(fee, final + fee - release)
    contingent = max(fee + cost, final - release)
    return min(final, repeated, contingent)


@njit
def path_limits(order, costs, sizes, release, fee, seed):
    # dp[k] is the minimum balance for k additional completions in the suffix.
    total = sizes.sum()
    inf = np.int64(1 << 60)
    dp = np.full(total + 1, inf, np.int64)
    dp[0] = 0
    end = 0
    for pos in range(len(order) - 1, -1, -1):
        index = order[pos]
        step = np.full(total + 1, inf, np.int64)
        for k in range(sizes[index] + 1):
            price = costs[index, k]
            for j in range(end + 1):
                value = needed(price, release[index], fee, dp[j])
                step[k + j] = min(step[k + j], value)
        end += sizes[index]
        dp = step
    best = total
    while dp[best] > seed:
        best -= 1
    return best, dp[total]
