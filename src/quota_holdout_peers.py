from copy import copy
from functools import lru_cache

import numpy as np

from quota_carry import controller, observe
from quota_duration import FEE_US, FLAT


def option(block, widths, base, opening, hits, checked, adjust=None):
    obs = observe(block, None, base, opening)

    @lru_cache(None)
    def prepare(periods):
        state = copy(obs)
        if adjust is not None:
            adjust(state, periods)
        return controller(state)

    fixed = int((hits <= base).sum())
    first = np.full(len(block), base * opening[0] // 100)

    @lru_cache(None)
    def score(units, economy, periods):
        _, solve = prepare(periods)
        work, calls, change = solve(units, economy)
        assert (work <= 2 * base).all() and ((work >= base) | (work >= hits)).all()
        assert (work.sum() - len(block) * base) * FLAT + (calls - 1) * FEE_US + change == 0
        waves = (first, obs.paid - first, work - obs.paid)
        assert sum(bool(np.any(w)) for w in waves) == calls
        for volume in waves:
            assert volume.min() >= 0 and volume.sum() < 10_000_000
            assert volume @ widths <= 4_700_000_000
        for s, amount in zip(block, work):
            key = (s.molecule, base, int(amount))
            if key not in checked:
                prefix = s.delivered(base)
                assert np.array_equal(prefix, s.delivered(amount)[: len(prefix)])
                checked.add(key)
        return int((work >= hits).sum()), int(change), calls

    def action(balance, policy, last, remaining):
        if balance < FEE_US:
            return fixed, 0, 1
        periods = remaining if policy == "horizon" else 1
        horizon = remaining + 1 if adjust is not None else 1
        dispatch, _ = prepare(horizon)
        choice = dispatch(balance, "economy", last, reserve=periods * FEE_US)
        return score(*choice, horizon)

    return action
