"""Vary the launch charge, shot price and advance in a common 50,000-shot opening.

A launch occurs per logical wave. In a price interval [L,H], incremental
usage relative to fixed service never exceeds the bill at H for recipients
and L for donors. The robust model requires coverage for every such price
vector. A zero fee is a mechanism check. At a positive fee, independently
vary the extra credit above the fixed allocation. No future grant can be
spent early. Orders and observations are paired across all interventions.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import permutations

import numpy as np
import pandas as pd

from publication_data import save
from quota_audit import compare, read
from quota_carry import controller, observe
from quota_credit import path_limits
from quota_duration import FEE_US, maximum_increase
from quota_stream import BATCHES, dataset
from quota_threshold import RULES, execute
from study_config import BASES

OPENING = 50_000


def conditions(pilot):
    if pilot:
        return [(350, 350, FEE_US, m) for m in (1, 2)] + [(250, 500, FEE_US, 1), (350, 350, 0, 0)]
    point = [(350, 350, FEE_US, m) for m in (1, 2, 4, 7)]
    fees = [(350, 350, f, 1) for f in (0, 500_000, 1_000_000, 4_000_000, 8_000_000)]
    prices = [(c, c, FEE_US, 1) for c in (250, 300, 500, 1000)]
    boxes = [(250, h, FEE_US, 1) for h in (350, 500, 1000)]
    return point + fees + prices + boxes


def build(source, base, rep):
    samples, hits, widths = dataset(source, base, rep)
    opening = (100 * OPENING // base, "release")
    obs = observe(samples, None, base, opening)
    # On these seven cohorts at least one hits at 50k. One hit finances
    # the optional checkpoint for every price/fee combination below.
    assert (hits <= OPENING).any() and obs.waves == 2
    assert (base - OPENING) * 250 >= 8_000_000
    fixed = int((hits <= base).sum())
    deficit = np.sort(hits[(hits > base) & (hits <= 2 * base)] - base)
    release = int(np.maximum(0, base - hits).sum())
    return obs, hits, widths, fixed, deficit, release


def policy(item, lower, upper, fee):
    obs, hits, widths, fixed, _, _ = item
    dispatch, solve = controller(obs, lower=lower, upper=upper, fee=fee)

    @lru_cache(None)
    def check(units, economy):
        work, jobs, change = solve(units, economy)
        assert ((work >= obs.base) | (work >= hits)).all() and work.max() <= 2 * obs.base
        assert work.sum() < 10_000_000 and work @ widths <= 4_700_000_000
        assert -change == maximum_increase(work - obs.base, jobs, lower, upper, fee)
        return int((work >= hits).sum()), change, jobs

    def action(balance, method, last):
        order = dispatch(balance, method, last)
        return (fixed, 0, 1) if order is None else check(*order)

    return action


def trial(job):
    base, rep, pilot = job
    items = [build(name, base, rep) for name in BATCHES]
    orders = np.array(list(permutations(range(len(items)))))
    reference = sum(x[3] for x in items)
    deficits = [x[4] for x in items]
    sizes = np.array(list(map(len, deficits)), np.int64)
    releases = np.array([x[5] for x in items], np.int64)
    all_costs = np.sort(np.concatenate(deficits)).cumsum()
    matrix = np.zeros((len(items), 1 + sizes.max()), np.int64)
    for i, d in enumerate(deficits):
        matrix[i, 1 : len(d) + 1] = d.cumsum()
    rows = []
    for lower, upper, fee, multiple in conditions(pilot):
        credit = fee * multiple
        actions = [policy(x, lower, upper, fee) for x in items]
        prices = [x * upper for x in deficits]
        # Report the worst increment for interval prices. Absolute usage is
        # only meaningful when prices are fixed.
        fixed = 217 * base * lower + len(items) * fee
        limit = fixed + credit
        once = reference + np.count_nonzero(all_costs * upper <= credit)
        informed = reference + np.count_nonzero(all_costs * lower <= credit)
        costs, gains = matrix * upper, releases * lower
        best = np.array(
            [reference + path_limits(x, costs, sizes, gains, fee, credit)[0] for x in orders]
        )
        assert (best >= once).all()
        controls = {
            name: execute(orders, actions, prices, name, limit, fee=fee, initial=credit)
            for name in RULES
        }
        for rule, twin in [("renew", "drain"), ("economy", "spend")]:
            saved, greedy = controls[rule], controls[twin]
            filled, baseline = saved["filled"], greedy["improved"]
            assert (filled <= best).all() and (baseline <= best).all()
            assert (filled >= reference).all() and (saved["spent"] <= limit / 1e6 + 1e-8).all()
            if fee == 0:
                np.testing.assert_array_equal(filled, baseline)
            rows.append(
                dict(
                    base=base,
                    rep=rep,
                    lower_us=lower,
                    upper_us=upper,
                    fee_s=fee / 1e6,
                    fees=multiple,
                    method=rule,
                    orders=len(orders),
                    reference=reference,
                    once=once,
                    informed_once=informed,
                    best=best.mean(),
                    filled=filled.mean(),
                    greedy_upper=baseline.mean(),
                    blocked=greedy["skipped"].mean(),
                    missed=saved["skipped"].mean(),
                    wins=(filled > baseline).sum(),
                    ties=(filled == baseline).sum(),
                    losses=(filled < baseline).sum(),
                    worst_increment=(saved["spent"] - fixed / 1e6).mean(),
                    max_increment=(saved["spent"] - fixed / 1e6).max(),
                    min_gain_over_informed=int(filled.min() - informed),
                )
            )
    return rows


def main(pilot):
    tasks = [(b, r, pilot) for b in BASES for r in range(1 if pilot else 12)]
    if pilot:
        parts = list(map(trial, tasks))
    else:
        with ProcessPoolExecutor(3) as pool:
            parts = list(pool.map(trial, tasks))
    data = pd.DataFrame([row for part in parts for row in part])
    assert (data.max_increment <= data.fee_s * data.fees + 1e-7).all()
    assert (data.orders == data.wins + data.ties + data.losses).all()
    known = read("threshold").query('state == "all" and arm >= 0 and rep in @data.rep')
    common = data.query("fee_s==2 and fees==1 and lower_us==350 and upper_us==350")
    compare(
        common,
        known,
        ["base", "rep", "method"],
        ["best", "once", "reference", "filled", "greedy_upper", "wins", "ties", "losses", "missed"],
    )
    group = data.groupby(["base", "lower_us", "upper_us", "fee_s", "fees", "method"])
    summary = group[
        [
            "reference",
            "once",
            "informed_once",
            "best",
            "filled",
            "greedy_upper",
            "blocked",
            "missed",
            "worst_increment",
        ]
    ].mean()
    summary["min_gain_over_informed"] = group.min_gain_over_informed.min()
    summary["max_increment"] = group.max_increment.max()
    for name in ("orders", "wins", "ties", "losses"):
        summary[name] = group[name].sum()
    summary["gain"] = summary.filled - summary.greedy_upper
    summary = summary.reset_index()
    print(
        summary[summary.method.eq("renew")][
            [
                "base",
                "lower_us",
                "upper_us",
                "fee_s",
                "fees",
                "informed_once",
                "best",
                "filled",
                "greedy_upper",
                "gain",
                "blocked",
                "missed",
                "losses",
            ]
        ]
        .round(3)
        .to_string(index=False)
    )
    if not pilot:
        save(data, "quota_stream_prices")
        save(summary, "quota_stream_prices_summary")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["pilot", "full"])
    main(cli.parse_args().stage == "pilot")
