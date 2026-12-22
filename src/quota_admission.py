from functools import lru_cache

import numpy as np

from quota_budget import curves
from quota_carry import controller, paid_state
from quota_distinct import QUOTA
from quota_duration import FEE_US, FLAT
from quota_launch import training as development_sequences
from quota_reserve import TICK, evidence
from quota_trigger_study import checkpoint, training


@lru_cache(None)
def development(target):
    metadata, times = training()
    if target == QUOTA:
        return metadata, times * TICK
    events = [x[target - 1] if len(x) >= target else 1_500_001 for x in development_sequences()]
    return metadata, np.array(events).reshape(len(metadata), -1)


def forecasts(metadata, target):
    train, hits = development(target)
    distances = ((metadata[:, None, :] - train[None, :, :]) ** 2).sum(2)
    k = int(np.ceil(np.sqrt(len(train))))
    neighbours = np.argsort(distances, axis=1, kind="stable")[:, :k]
    events = hits[neighbours].reshape(len(metadata), -1)
    return ((np.sort(events, axis=1) + TICK - 1) // TICK) * TICK


def plan(base, target, forecast, width):
    opening = min(25 * target, base // 2) // TICK * TICK
    assert 0 < opening < base
    standard = np.full(len(forecast), opening)
    adapted = standard.copy()
    # A strict majority of k neighbours, counting one complete neighbour's
    # worth of replays as 1/k. Choose the earliest qualifying quantile.
    k = int(np.ceil(np.sqrt(len(training()[0]))))
    assert forecast.shape[1] % k == 0
    required = (k // 2 + 1) * (forecast.shape[1] // k)
    amount = forecast[:, required - 1]
    witness = np.lexsort((width, amount))[0]
    credible = (base - amount[witness]) * FLAT >= 2 * FEE_US
    if credible:
        adapted[witness] = max(opening, amount[witness])
    return standard, adapted, bool(credible)


def observe_paid(samples, base, first, target):
    if target == QUOTA:
        state = checkpoint(samples, base, FLAT, (-1, first, None, 0.0), True)
        return paid_state(base, *state)
    seen, a, b = evidence(samples, first)
    active = seen < target
    release = (base - first[~active]).sum() * FLAT
    if not active.any() or release < FEE_US:
        return paid_state(base, first, 1, seen, a, b, target)
    widths = base - first[active]
    success = curves(a[active], b[active], target - seen[active], widths)[:, ::TICK]
    grid = TICK * np.arange(success.shape[1])
    gain = success * (widths[:, None] - grid)
    extra = grid[gain.argmax(axis=1)]
    paid = first.copy()
    paid[active] += np.where(extra > 0, extra, widths)
    assert np.all(paid <= base)
    return paid_state(base, paid, 2, *evidence(samples, paid), target)


def admission_action(samples, base, target, forecast, widths, hits, *, checked=None):
    standard, guarded, credible = plan(base, target, forecast, widths)
    fixed = int((hits <= base).sum())
    default = (fixed, 0, 1)
    reference = [s.delivered(base, target) for s in samples]
    if checked is None:
        checked = set()

    @lru_cache(None)
    def prepare(adapt):
        first = guarded if adapt else standard
        obs = observe_paid(samples, base, first, target)
        dispatch, solve = controller(obs)

        @lru_cache(None)
        def audited(units, economical):
            work, calls, change = solve(units, economical)
            assert ((work >= base) | (work >= hits)).all() and work.max() <= 2 * base
            assert (work.sum() - len(samples) * base) * FLAT + (calls - 1) * FEE_US + change == 0
            for volume in (first, obs.paid - first, work - obs.paid):
                assert volume.min() >= 0 and volume.sum() < 10_000_000
                assert volume @ widths <= 4_700_000_000
            for s, count, prior in zip(samples, work, reference):
                key = s.molecule, base, target, int(count)
                if key not in checked:
                    got = s.delivered(count, target)
                    assert np.array_equal(prior, got[: len(prior)])
                    checked.add(key)
            return int((work >= hits).sum()), int(change), calls

        return dispatch, audited

    def act(balance, method, last, remaining):
        if balance < FEE_US:
            return default
        guard = method in ("admit", "admit_save", "skip", "gate")
        if guard and not credible and balance < 2 * FEE_US and not last:
            return default
        adapt = (
            method in ("admit", "admit_save", "probe", "gate")
            and balance < 2 * FEE_US
            and not last
            and not np.array_equal(standard, guarded)
        )
        mode = "economy" if method == "admit_save" else method
        dispatch, audited = prepare(adapt)
        horizon = remaining if method in ("admit", "admit_save", "horizon") else 1
        result = audited(
            *dispatch(
                balance,
                mode,
                last,
                reserve=horizon * FEE_US,
                periods=remaining + 1 if method == "pace" else 1,
            )
        )
        outgoing = balance + result[1]
        assert outgoing >= 0
        if mode not in ("drain", "pace", "spend") and not last and balance >= 2 * FEE_US:
            assert outgoing >= FEE_US
        if adapt and (hits <= guarded).any():
            assert outgoing >= FEE_US
        return result

    return act, credible, int(np.sum(guarded - standard))
