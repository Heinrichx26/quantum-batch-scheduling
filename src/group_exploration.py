"""Parupudi & Ghatak, IEEE TSP 2026. Algorithms 1-2 with estimated priors.

The common adapter supplies bounded rewards. We use the paper's Gaussian
plug-in threshold with conservative Bernoulli variance 1/4. Each member of
a group consumes one simulation. The arm set always has power-of-two size.
"""

import numpy as np


def select(samples, budget):
    k = len(samples)
    bits = k.bit_length() - 1
    assert k == 1 << bits
    warm = budget // (2 * k)
    repetitions = (budget - k * warm) // (bits * (k // 2))
    m = samples[:, :warm].mean(axis=1)
    count = np.full(k, warm)
    low, second, top = np.sort(m)[[0, -2, -1]]
    delta = top - (second + low) / 2
    upper = top - (1 - 2 / k) * delta
    lower = top - delta
    gap = max(upper - lower, 1e-12)
    best = 0
    for bit in range(bits):
        group = np.flatnonzero(np.arange(k) & (1 << bit))
        initial = m[group].mean()
        inside = np.logaddexp(0.0, (upper - initial) / max(1e-12, (1 - 2 / k) * (second - low)))
        outside = np.logaddexp(0.0, (initial - lower) / max(1e-12, second - low))
        threshold = (upper + lower) / 2 + 0.5 * (inside - outside) / (k * repetitions * gap)
        observed = np.mean([samples[i, count[i] : count[i] + repetitions].mean() for i in group])
        count[group] += repetitions
        if observed > threshold:
            best |= 1 << bit
    return best, count
