import numpy as np

FEE = 2_000_000


def forward(order, prices, releases, credit):
    """Best balance after each arrival with exactly j supplementary deliveries."""
    width = sum(len(x) - 1 for x in prices) + 1
    state = np.full((len(order), width), -1, np.int64)
    state[:, 0] = credit
    for events in order.T:
        updated = np.full_like(state, -1)
        for batch, costs in enumerate(prices):
            indices = np.flatnonzero(events == batch)
            if not len(indices):
                continue
            available = state[indices]
            outcomes = np.full_like(available, -1)
            gain = releases[batch]
            for k, price in enumerate(costs):
                old = available[:, : width - k]
                # Full prefixes first, or keep a fee to complete outstanding floors.
                best = old - price
                after_reply = np.where(old >= FEE, best + gain - FEE, -1)
                # A first call with prepaid supplements may succeed by itself.
                upfront = np.where(old >= FEE + price, best + gain, -1)
                best = np.maximum(best, np.maximum(after_reply, upfront))
                np.maximum(outcomes[:, k:], best, out=outcomes[:, k:])
            updated[indices] = outcomes
        state = updated
    assert (state[:, 0] >= 0).all()
    return width - 1 - (state[:, ::-1] >= 0).argmax(axis=1)
