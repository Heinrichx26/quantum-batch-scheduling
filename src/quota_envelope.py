import numpy as np

from study_config import FEE, UNIT


def limits(hit, base, fee=FEE / UNIT):
    reference = np.count_nonzero(hit <= base)
    released = np.maximum(base - hit, 0).sum()
    prices = np.sort(hit[(hit > base) & (hit <= 2 * base)] - base)
    costs = prices.cumsum()
    once = reference + np.count_nonzero(costs <= fee)
    twice = reference + np.count_nonzero(costs <= released)
    return dict(
        reference=reference,
        oracle=once,
        two_call=twice,
        envelope=max(once, twice),
        attainable=reference + len(costs),
        released_max=released,
    )
