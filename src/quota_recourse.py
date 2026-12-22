"""Paid-prefix observation policy with smallest guaranteed settlement charge.

Forecasting uses only archived requests that were complete before volume 9.
After the first response, the remaining time laws come from paid singleton
counts. All decisions before execution use only those laws, paid observations
and remaining credit. The evaluator alone reads unpurchased hitting times.
"""

from copy import copy
from functools import lru_cache

import numpy as np
import pandas as pd

from publication_data import save
from quota_admission import development
from quota_audit import read
from quota_budget import curves
from quota_carry import controller, paid_state
from quota_duration import FEE_US, FLAT
from quota_molecules import first_discoveries
from quota_refund import empirical, maximize
from quota_reserve import TICK, evidence
from quota_scarce import Law, history_meta, sparse
from quota_sufficient import least_work

TARGETS = (500, 1000, 2000, 4000, 8000)


def histories(pilot):
    meta = history_meta()
    rows = []
    for row in (meta.head(3) if pilot else meta).itertuples():
        for rep in range(12):
            first = first_discoveries(row, rep)
            assert len(first) == row.unique and np.all(np.diff(first) > 0)
            for target in TARGETS:
                hit = int(first[target - 1]) if len(first) >= target else row.n + 1
                rows.append(dict(molecule=row.molecule, rep=rep, target=target, hit=hit))
    result = pd.DataFrame(rows)
    for target, g in result.groupby("target"):
        actual = g.pivot(index="molecule", columns="rep", values="hit")
        expected = development(target)[1]
        part = meta.head(3 if pilot else len(expected))
        grid = TICK if target == 2000 else 1
        rounded = ((actual.loc[part.molecule].to_numpy() + grid - 1) // grid) * grid
        np.testing.assert_array_equal(rounded, expected[: len(part)])
    old = read("sparse_history")
    pd.testing.assert_frame_equal(
        result.query("target>=4000").reset_index(drop=True), old.iloc[: len(result) * 2 // 5]
    )
    print("verified history", len(result), flush=True)
    if not pilot:
        save(result, "quota_recourse_history")


@lru_cache(None)
def records(target):
    meta = history_meta()
    rows = read("recourse_history")
    values = rows[rows.target == target].pivot(index="molecule", columns="rep", values="hit")
    assert values.shape == (245, 12) and values.notna().all().all()
    return meta[["ne", "no"]].to_numpy(), values.loc[meta.molecule].to_numpy()


def forecast(features, target, history_size=245):
    train, hits = records(target)
    train, hits = train[:history_size], hits[:history_size]
    distance = np.linalg.norm(features[:, None, :] - train[None, :, :], axis=2)
    index = np.argsort(distance, axis=1, kind="stable")[:, :6]
    times = hits[index].reshape(len(features), -1)
    weights = 1.0 / (1.0 + np.take_along_axis(distance, index, axis=1))
    weights = np.repeat(weights, hits.shape[1], axis=1)
    weights /= weights.sum(1, keepdims=True)
    order = np.argsort(times, axis=1, kind="stable")
    return Law(
        np.take_along_axis((times + TICK - 1) // TICK * TICK, order, 1),
        np.take_along_axis(weights, order, 1),
    )


def revisit(used, base, target, seen, a, b):
    """Extra checkpoint must cover the price of its own contingent follow-up."""
    pending = (seen < target) & (used < base)
    if not pending.any():
        return used
    width = base - used[pending]
    success = curves(a[pending], b[pending], target - seen[pending], width)[:, ::TICK]
    grid = np.minimum(used[pending, None] + np.arange(success.shape[1]) * TICK, base)
    order, value, _ = maximize(grid, success, base, FLAT, FEE_US)
    if value <= 0.0:
        return used
    updated = used.copy()
    updated[pending] = order
    return updated


def observe(block, base, first, target, refresh, required=FEE_US):
    seen, a, b = evidence(block, first)
    released = (base - first[seen >= target]).sum() * FLAT
    if refresh and released >= required:
        paid = revisit(first, base, target, seen, a, b)
        if np.any(paid > first):
            return paid_state(base, paid, 2, *evidence(block, paid), target)
    return paid_state(base, first, 1, seen, a, b, target)


def adjust_tolerance(state, periods):
    # Divide the planning tolerance among observed active requests and the
    # remaining batches. The pathwise commitment never uses this estimate.
    n = len(state.predictions)
    if n:
        low = np.zeros(n, int)
        high = low + state.base // TICK
        state.economical, _ = least_work(state.predictions, low, high, 0.05 / (n * periods))


def action_for(block, widths, base, target, law, hits, checked, mode):
    minimum = max(TICK, min(25 * target, base // 2) // TICK * TICK)
    first, value, _ = empirical(law.times, law.weights, minimum, base, FLAT, FEE_US)
    # In a batch with profitable supplements the next launch can serve both
    # mandatory prefixes and planned top-ups. The shared-fee envelope applies
    # when its expected proceeds can also cover one later observation.
    choices = np.maximum(minimum, np.minimum(law.times, base))
    gain = (base - choices) * FLAT * np.cumsum(law.weights, axis=1)
    index = np.argmax(gain, axis=1)
    net = gain.max(1).sum() - FEE_US
    unsupported = sparse(base, target)
    shared = mode == "fixed_charge" or (mode != "refund_only" and not unsupported and net >= FEE_US)
    if shared:
        # A zero predicted release leaves the full prefix equally optimal.
        # Use it to observe the whole deficit before deciding top-ups.
        first = np.where(gain.max(1) > 0.0, choices[np.arange(len(block)), index], base)
        value = net
    if mode == "half":
        first = np.full(len(block), base // 2)
    if value <= 0.0 and mode != "half":
        first = np.full(len(block), minimum)
    # Protect the next fee when the current batch needs the last one. A
    # single witness is sufficient for the sharp lower probability over all
    # joint laws. Leave one of six neighbours as the planning margin.
    protected = first.copy()
    count = law.times.shape[1]
    quantile = law.quantiles()[:, 5 * count // 6 - 1]
    witness = int(np.argmin(quantile))
    protected[witness] = max(first[witness], quantile[witness])
    credible = (base - protected[witness]) * FLAT >= FEE_US
    fixed = int((hits <= base).sum())
    before = [s.delivered(base, target) for s in block]

    @lru_cache(None)
    def observation(guard):
        start = protected if guard else first
        required = 2 * FEE_US if guard else FEE_US
        return observe(block, base, start, target, mode != "one_probe", required)

    @lru_cache(None)
    def prepare(guard, periods):
        start = protected if guard else first
        state = copy(observation(guard))
        if mode != "fixed_tolerance":
            adjust_tolerance(state, periods)
        dispatch, solve = controller(state)

        @lru_cache(None)
        def audited(units, economy, last):
            work, calls, change = solve(units, economy)
            if units and not last:
                f = state.predictions
                index = (work[state.active] - base) // TICK
                if (f[np.arange(len(index)), index] - f[:, 0]).sum() <= 0.05:
                    work, calls, change = solve(0, True)
            assert (work <= 2 * base).all() and ((work >= base) | (work >= hits)).all()
            assert (work.sum() - len(block) * base) * FLAT + (calls - 1) * FEE_US + change == 0
            waves = (start, state.paid - start, work - state.paid)
            assert sum(bool(np.any(w)) for w in waves) == calls
            for volume in waves:
                assert volume.min() >= 0 and volume.sum() < 10_000_000
                assert volume @ widths <= 4_700_000_000
            for s, amount, prefix in zip(block, work, before):
                key = (s.molecule, base, target, int(amount))
                if key not in checked:
                    assert np.array_equal(prefix, s.delivered(amount, target)[: len(prefix)])
                    checked.add(key)
            return int((work >= hits).sum()), int(change), calls

        return dispatch, audited

    def action(balance, method, last, remaining):
        reserve = remaining * FEE_US if mode != "greedy" else 0
        if balance < FEE_US or (value <= 0 and balance <= reserve + FEE_US and mode != "half"):
            return fixed, 0, 1
        guard = (
            not last
            and balance < 2 * FEE_US
            and value >= FEE_US
            and not unsupported
            and mode not in ("greedy", "half", "no_gate")
        )
        if guard and not credible:
            return fixed, 0, 1
        dispatch, audited = prepare(guard, remaining + 1)
        choice = dispatch(balance, "economy", last, reserve=reserve)
        outcome = audited(*choice, last)
        assert balance + outcome[1] >= 0
        return outcome

    return action
