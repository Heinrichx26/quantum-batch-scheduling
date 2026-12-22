from math import exp, lgamma, log

import numpy as np
from numba import njit


@njit
def tail(alpha, beta, targets, caps):
    # P(T>d) under the beta-negative-binomial. Each local tail ends at its cap.
    # Maintain the log mass up to the mode even for improbable long successes.
    n = len(targets)
    s = np.zeros((n, caps.max() + 1))
    for i in range(n):
        a, b, r, cap = alpha[i], beta[i], targets[i], caps[i]
        s[i, : min(r, cap)] = 1.0
        if r >= cap:
            continue
        lp = lgamma(a + r) - lgamma(a) + lgamma(a + b) - lgamma(a + b + r)
        mass = exp(lp)
        survive = 1.0
        for d in range(r, cap):
            survive = max(0.0, survive - mass)
            s[i, d] = survive
            ratio = d * (b + d - r) / ((d - r + 1.0) * (a + b + d))
            if lp < -650.0:
                lp += log(ratio)
                mass = exp(lp)
            else:
                mass *= ratio
    return s
