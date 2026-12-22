"""Same opening and observations as the frozen policy, replace pricing only.

Choose the price and rate on volumes 9-10 before testing on volumes 11-13.
Reproduce the sealed controller in the common adapter before every comparison.
The raw and repaired transfers use the same tuning budget. Temperatures and
rates are expressed per B-shot purchase, then converted to microseconds.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache
from itertools import product

import numpy as np
import pandas as pd

from publication_data import save
from quota_audit import read
from quota_carry import controller
from quota_distinct import DATA, QUOTA
from quota_duration import FEE_US, FLAT
from quota_oacp import decision, proposal
from quota_recourse import adjust_tolerance, forecast, observe
from quota_recourse_test import DEVELOPMENT, NEW, verify
from quota_refund import empirical
from quota_reserve import TICK
from quota_scarce import sparse
from quota_stream import dataset
from study_config import BASES, ORDER

PRICES = (0.0, 0.125, 0.5, 1.0, 2.0, 4.0, 8.0)
RATES = (0.0625, 0.25, 1.0, 4.0, 16.0)
METHODS = ("oacp", "repair")


def verify_choice(count):
    rng = np.random.default_rng(150704)
    for _ in range(count):
        n, width = rng.integers([1, 2], [5, 8])
        values = np.sort(rng.random((n, width)), axis=1)
        step = int(rng.integers(1, 10))
        charge = int(rng.integers(0, 10))
        price = rng.random() * 0.1
        selected = proposal(values, price, step, charge)
        choices = np.array(list(product(range(width), repeat=n)))
        spent = choices.sum(1) * step + charge * (choices.sum(1) > 0)
        utility = values[np.arange(n), choices].sum(1) - spent * price
        ix = (choices == selected).all(1)
        assert abs(utility.max() - utility[ix].item()) < 1.0e-8
        budget = int(rng.integers(0, n * step * width + 1))
        for repair in (True, False):
            order, updated, denied = decision(values, budget, price, 1.0, 0.1, step, charge, repair)
            assert denied == (spent[ix].item() > budget)
            if denied and not repair:
                assert updated == price and not order.any()
            else:
                total = spent[(choices == order).all(1)].item()
                assert (
                    total <= budget and abs(updated - max(0.0, price + 0.1 * (total - 1))) < 1.0e-10
                )


def initial_offers(law, base):
    minimum = min(25 * QUOTA, base // 2)
    first, value, _ = empirical(law.times, law.weights, minimum, base, FLAT, FEE_US)
    choices = np.clip(law.times, minimum, base)
    gross = (base - choices) * FLAT * law.weights.cumsum(1)
    expected = gross.max(1)
    assert not sparse(base, QUOTA)
    if expected.sum() >= 2 * FEE_US:
        first = np.where(expected > 0.0, choices[np.arange(len(first)), gross.argmax(1)], base)
        value = expected.sum() - FEE_US
    if value <= 0.0:
        first = np.full(len(first), minimum)
    times = law.quantiles()[:, 5 * law.times.shape[1] // 6 - 1]
    witness = times.argmin()
    protected = first.copy()
    protected[witness] = max(first[witness], times[witness])
    credible = (base - protected[witness]) * FLAT >= FEE_US
    return first, protected, credible, value


def build(samples, widths, base, law, hits, checked):
    first, protected, credible, value = initial_offers(law, base)
    fixed = int((hits <= base).sum())
    grant = len(first) * base * FLAT + FEE_US

    @lru_cache(None)
    def state(guard):
        start = protected if guard else first
        return observe(samples, base, start, QUOTA, True, FEE_US * (1 + int(guard)))

    @lru_cache(None)
    def common(guard, periods):
        obs = copy(state(guard))
        adjust_tolerance(obs, periods)
        return controller(obs)

    def act(balance, remaining, method, price, rate):
        last = remaining == 0
        inactive = balance < FEE_US or (value <= 0 and balance <= (remaining + 1) * FEE_US)
        guard = not last and balance < 2 * FEE_US and value >= FEE_US
        if inactive or (guard and not credible):
            updated = max(0.0, price - rate * FEE_US / 3)
            return fixed, balance, 1, updated, False
        obs = state(guard)
        if method == "primary":
            dispatch, finish = common(guard, remaining + 1)
            units, economy = dispatch(balance, "economy", last, reserve=remaining * FEE_US)
            work, calls, _ = finish(units, economy)
            if units and not last:
                k = (work[obs.active] - base) // TICK
                f = obs.predictions
                if (f[np.arange(len(k)), k] - f[:, 0]).sum() <= 0.05:
                    work, calls, _ = finish(0, True)
            updated, denied = price, False
        else:
            mandatory = np.any(obs.paid < obs.floor)
            available = balance + obs.release * FLAT - (obs.waves + int(mandatory) - 1) * FEE_US
            start = 0 if mandatory else FEE_US
            assert available >= 0
            extra, updated, denied = decision(
                obs.predictions,
                available,
                price,
                FEE_US / 3,
                rate,
                TICK * FLAT,
                start,
                method == "repair",
            )
            work = obs.floor.copy()
            work[obs.active] += extra * TICK
            calls = obs.waves + int(np.any(work > obs.paid))
        outgoing = balance + grant - FLAT * int(work.sum()) - calls * FEE_US
        assert (
            outgoing >= 0 and (work <= 2 * base).all() and ((work >= base) | (work >= hits)).all()
        )
        initial = protected if guard else first
        for wave in (initial, obs.paid - initial, work - obs.paid):
            assert wave.min() >= 0 and wave.sum() < 10_000_000 and wave @ widths <= 4_700_000_000
        for sample, w in zip(samples, work):
            key = (sample.molecule, base, int(w))
            if key not in checked:
                old = sample.delivered(base)
                assert np.array_equal(old, sample.delivered(w)[: len(old)])
                checked.add(key)
        return int((work >= hits).sum()), outgoing, calls, updated, denied

    return act


def run(task):
    name, rep, parameters = task
    meta = pd.read_csv(DATA / (name + ".csv"))
    laws = forecast(meta[["ne", "no"]].to_numpy(), QUOTA)
    stem = "recourse_comparison" if name in DEVELOPMENT else "recourse_" + name
    fixed = read(stem).query('target==@QUOTA and volume==@name and rep==@rep and method=="primary"')
    rows, checked = [], set()
    for base in BASES:
        samples, hits, widths = dataset(name, base, rep)
        ref = fixed[fixed.base == base].set_index("arrival")
        groups = np.array_split(np.arange(len(samples)), 3)
        actions = [
            build(
                [samples[i] for i in ids], widths[ids], base, laws.subset(ids), hits[ids], checked
            )
            for ids in groups
        ]
        unit = base * FLAT
        for order in ORDER:
            label = "-".join(map(str, order))
            known = ref.loc[label]
            for method, initial, eta in [("primary", 0.0, 0.0)] + parameters[base]:
                balance = FEE_US
                price = initial / unit
                filled, jobs, rejected, blocked = 0, 0, 0, 0
                for pos, index in enumerate(order):
                    blocked += int(balance < FEE_US)
                    gain, balance, calls, price, denied = actions[index](
                        balance, 2 - pos, method, price, eta / unit**2
                    )
                    filled += gain
                    jobs += calls
                    rejected += int(denied)
                spent = known.cap - balance / 1.0e6
                assert known.reference <= filled <= known.best and spent <= known.cap
                if method == "primary":
                    assert filled == known.filled and abs(spent - known.spent) < 1.0e-7
                    assert jobs == known.jobs and int(blocked > 0) == known.blocked
                    continue
                rows.append(
                    dict(
                        volume=name,
                        rep=rep,
                        base=base,
                        arrival=label,
                        method=method,
                        initial=initial,
                        eta=eta,
                        filled=filled,
                        spent=spent,
                        jobs=jobs,
                        primary=known.filled,
                        primary_s=known.spent,
                        best=known.best,
                        rejected=rejected,
                        blocked=int(blocked > 0),
                        win=int(known.filled > filled),
                        loss=int(known.filled < filled),
                    )
                )
    return rows


def main(stage):
    verify()
    pilot = stage == "pilot"
    verify_choice(12 if pilot else 512)
    if stage == "full":
        names = NEW
        frozen = read("oacp_parameters")
        params = {
            b: list(
                frozen.loc[frozen.base == b, ["method", "initial", "eta"]].itertuples(
                    index=False, name=None
                )
            )
            for b in BASES
        }
    else:
        names = DEVELOPMENT
        params = {b: list(product(METHODS, PRICES, RATES)) for b in BASES}
    jobs = [(v, r, params) for v in names for r in range(1 if pilot else 12)]
    if pilot:
        df = pd.DataFrame([x for j in jobs for x in run(j)])
    else:
        with ProcessPoolExecutor(3) as pool:
            df = pd.DataFrame([x for part in pool.map(run, jobs) for x in part])
    group = ["base", "method", "initial", "eta"]
    assert not df.duplicated(group + ["volume", "rep", "arrival"]).any()
    totals = df.groupby(group)[
        ["filled", "spent", "primary", "primary_s", "best", "rejected"]
    ].mean() * len(names)
    totals[["blocked", "win", "loss"]] = df.groupby(group)[["blocked", "win", "loss"]].mean()
    table = totals.reset_index().sort_values(["filled", "spent"], ascending=[False, True])
    selected = table.drop_duplicates(["base", "method"])
    print(selected.round(4).to_string(index=False))
    if not pilot:
        if stage == "development":
            save(table, "quota_oacp_grid")
            save(selected, "quota_oacp_parameters")
        else:
            assert len(df) == 864 and len(table) == 4
            save(df, "quota_oacp_paths")
            save(table, "quota_oacp_summary")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["pilot", "development", "full"])
    main(cli.parse_args().stage)
