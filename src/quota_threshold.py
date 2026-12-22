import numpy as np

from quota_duration import FEE_US

RULES = ("drain", "renew", "spend", "economy")


def rescue(remaining, balances, prices):
    """Perfectly informed single-call supplements at every subsequent arrival."""
    # A suffix has at most seven batches. The value only depends on membership.
    masks = np.left_shift(1, remaining).sum(1)
    count = np.zeros(len(masks), int)
    for mask in np.unique(masks):
        costs = np.concatenate([p for j, p in enumerate(prices) if mask & (1 << j)])
        costs = np.sort(costs).cumsum()
        ids = np.flatnonzero(masks == mask)
        count[ids] = np.searchsorted(costs, balances[ids], side="right")
    return count


def execute(
    orders, actions, prices, method, limit, *, fee=FEE_US, initial=FEE_US, known_horizon=False
):
    balance = np.full(len(orders), initial, np.int64)
    filled = np.zeros(len(orders), int)
    rescued = np.zeros(len(orders), int)
    skipped = np.zeros(len(orders), int)
    total_calls = np.zeros(len(orders), int)
    for position, events in enumerate(orders.T):
        last = position == orders.shape[1] - 1
        eligible = balance >= fee
        skipped += ~eligible
        for i, action in enumerate(actions):
            idx = np.flatnonzero(events == i)
            observed, inverse = np.unique(balance[idx], return_inverse=True)
            remaining = (orders.shape[1] - position - 1,) if known_horizon else ()
            values = np.array([action(int(b), method, last, *remaining) for b in observed])
            done, change, calls = values[inverse].T
            balance[idx] += change
            filled[idx] += done
            total_calls[idx] += calls
        assert balance.min() >= 0 and (balance[~eligible] < fee).all()
        if not last:
            newly_locked = eligible & (balance < fee)
            future = orders[newly_locked, position + 1 :]
            rescued[newly_locked] = rescue(future, balance[newly_locked], prices)
    return dict(
        filled=filled,
        spent=(limit - balance) / 1e6,
        jobs=total_calls,
        skipped=skipped,
        rescued=rescued,
        improved=filled + rescued,
    )
