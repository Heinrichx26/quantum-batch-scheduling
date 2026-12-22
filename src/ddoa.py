"""Chen, INFORMS JOC 2026. Bernoulli specialization of upstream/ddoa/DDOA.R.

The exponential tilt for bounded two-point samples is logistic(logit(p)+x).
The equal tilted means therefore admit a closed form and require no root solver.
"""

from math import exp, log

import numpy as np
from numba import njit


@njit
def divergence(p, q):
    return p * log(p / q) + (1 - p) * log((1 - p) / (1 - q))


@njit
def select(samples, budget):
    k = len(samples)
    count = np.full(k, 12, np.int64)
    means = np.array([(1 + samples[i, :10].sum()) / 12 for i in range(k)])
    for _ in range(k * 10, budget):
        c = np.argmax(means)
        ties = False
        for j in range(k):
            if j != c and means[j] == means[c]:
                ties = True
                if count[j] < count[c]:
                    c = j
        pick = c
        if not ties:
            ratio = 0.0
            minimum = np.inf
            top = log(means[c] / (1 - means[c]))
            for j in range(k):
                if j == c:
                    continue
                other = log(means[j] / (1 - means[j]))
                tilt = (count[c] * top + count[j] * other) / (count[c] + count[j])
                u = 1 / (1 + exp(-tilt))
                a = max(divergence(u, means[c]), 0.0)
                b = max(divergence(u, means[j]), 1e-25)
                ratio += a / b
                v = count[c] * a + count[j] * b
                if v < minimum:
                    minimum, pick = v, j
            if ratio > 1:
                pick = c
        n = count[pick]
        means[pick] = (means[pick] * n + samples[pick, n - 2]) / (n + 1)
        count[pick] += 1
    return np.argmax(means), count - 2
