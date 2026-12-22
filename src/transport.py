"""Mukherjee and Tajer, IEEE TIT 2025, TCB Algorithm 1 with a hard simulation cap."""

from math import ceil, log, sqrt

import numpy as np
from numba import njit


@njit
def entropy(p):
    if p <= 0 or p >= 1:
        return 0.0
    return -p * log(p) - (1 - p) * log(1 - p)


@njit
def information(means, count, leader, shift):
    # Equations 14, 25--27, Bernoulli family with r_t = 1/t.
    n = count[leader] + shift
    best = np.inf
    runner = -1
    for i in range(len(count)):
        if i == leader:
            continue
        m = count[i] - shift / (len(count) - 1)
        mix = (n * means[leader] + m * means[i]) / (m + n)
        score = (n + m) * entropy(mix) - n * entropy(means[leader]) - m * entropy(means[i])
        if score < best:
            best, runner = score, i
    return best, runner


@njit
def select(samples, budget):
    k = len(samples)
    count = np.ones(k, np.int64)
    means = samples[:, 0].astype(np.float64)
    for t in range(k, budget):
        c = np.argmax(means)
        evidence, other = information(means, count, c, 0.0)
        # Finite horizon adaptation of (18), conservative Bernoulli GLR threshold.
        if evidence > log(2 * (k - 1) * t * t * t * t / 0.05):
            break
        i = np.argmin(count)
        if count[i] > ceil(sqrt(t / k)):
            projected, _ = information(means, count, c, 1.0)
            i = c if projected > evidence else other
        n = count[i]
        means[i] = (means[i] * n + samples[i, n]) / (n + 1)
        count[i] += 1
    return np.argmax(means), count
