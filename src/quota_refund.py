import numpy as np


def maximize(grid, probability, base, price, fee):
    """Include full prepayment at the end of each row. Return order and value."""
    assert price > 0 and fee >= 0 and np.all(grid[:, -1] == base)
    assert grid.shape == probability.shape and np.all(grid <= base)
    assert np.all((probability >= 0) & (probability <= 1))
    release = (base - grid) * price * probability
    failures = np.where(grid == base, 0.0, 1.0 - probability)
    refundable = release - fee * failures
    rows = np.arange(len(grid))
    prepaid = refundable.argmax(1)
    split = release.argmax(1)
    value = refundable[rows, prepaid].sum()
    other = release[rows, split].sum() - fee
    if other > value:
        return grid[rows, split], float(other), "shared"
    return grid[rows, prepaid], float(value), "refundable"


def empirical(times, weights, minimum, base, price, fee):
    # On a flat part of a CDF, later observations can only reduce the release.
    assert np.all(np.diff(times, axis=1) >= 0) and minimum <= base
    assert np.all(weights >= 0) and np.allclose(weights.sum(1), 1.0)
    n = len(times)
    grid = np.column_stack([np.full(n, minimum), np.clip(times, minimum, base), np.full(n, base)])
    mass = weights.cumsum(1)
    mass[:, -1] = 1.0
    prob = np.column_stack([((times <= minimum) * weights).sum(1), mass, np.ones(n)])
    # For tied jump times the final tied entry attains the entire mass.
    return maximize(grid, prob.clip(0.0, 1.0), base, price, fee)
