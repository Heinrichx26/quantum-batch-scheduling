"""Retain enough returned device time to cover historical submission delays.

The clock is a second planning target. For a candidate launch count j in
excess of the three fixed submissions, with allowance H(j), a closing
balance b covers the forecast turnaround exactly when b >= F+H(j)+3P.
The reserve is backed by real releases only. Service protection has priority
when a floor settlement would miss the time target. Held-out latencies enter
only after the actions have been chosen. All accounts use integer microseconds.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from publication_data import save
from quota_audit import read
from quota_carry import controller
from quota_distinct import DATA, QUOTA
from quota_duration import FEE_US, FLAT
from quota_oacp_test import initial_offers
from quota_recourse import adjust_tolerance, forecast, observe
from quota_recourse_audit import elapsed
from quota_recourse_test import DEVELOPMENT, NEW, verify
from quota_reserve import TICK
from quota_stream import dataset
from quota_turnaround import DEVICE, PLANNING, split_clock
from study_config import BASES, ORDER


@lru_cache(None)
def allowance():
    train = next(train for backend, train, _ in split_clock() if backend == DEVICE)
    rolls = []
    for _, windows in train:
        delays = np.r_[windows[0, :2], windows[:, 2]]
        np.testing.assert_array_equal(sliding_window_view(delays, 3), windows)
        rolls.append(sliding_window_view(delays, 9)[:, 3:].cumsum(1))
    totals = np.vstack(rolls)
    weights = np.concatenate([np.full(len(g), 1.0 / len(g)) for g in rolls])
    bounds = [0.0]
    for series in totals.T:
        order = series.argsort()
        selected = np.searchsorted(weights[order].cumsum(), 0.95 * weights.sum())
        bounds.append(series[order[selected]])
    assert np.all(np.diff(bounds) >= 0)
    return FEE_US + np.ceil(1.0e6 * (np.array(bounds) + 3 * PLANNING)).astype(np.int64)


def create(series, widths, base, law, hits, checked):
    first, protected, credible, value = initial_offers(law, base)
    fixed = int((hits <= base).sum())
    reserve_clock = allowance()

    @lru_cache(None)
    def paid(guard):
        return observe(
            series, base, protected if guard else first, QUOTA, True, FEE_US * (1 + int(guard))
        )

    @lru_cache(None)
    def prepare(guard, remaining):
        obs = copy(paid(guard))
        adjust_tolerance(obs, remaining + 1)
        return obs, controller(obs)

    def act(balance, remaining, excess, timed):
        guard = remaining > 0 and balance < 2 * FEE_US and value >= FEE_US
        if (
            balance < FEE_US
            or (value <= 0.0 and balance <= (remaining + 1) * FEE_US)
            or (guard and not credible)
        ):
            return fixed, balance, 1
        obs, (dispatch, finish) = prepare(guard, remaining)
        reserve = remaining * FEE_US
        if timed:
            # Reserve time under the full settlement call count. If no
            # top-up is purchased, an unnecessary launch is never charged.
            reserve = max(reserve, reserve_clock[excess + obs.jobs - 1])
        units, economy = dispatch(balance, "economy", False, reserve=reserve)
        work, jobs, change = finish(units, economy)
        if units and remaining:
            f = obs.predictions
            k = (work[obs.active] - base) // TICK
            if (f[np.arange(len(k)), k] - f[:, 0]).sum() <= 0.05:
                work, jobs, change = finish(0, True)
        assert (
            1 <= jobs <= 3 and ((work >= base) | (work >= hits)).all() and (work <= 2 * base).all()
        )
        assert balance + change >= 0
        assert (len(work) * base - work.sum()) * FLAT - (jobs - 1) * FEE_US == change
        if timed and (work > base).any():
            assert balance + change >= reserve_clock[excess + jobs - 1]
        start = protected if guard else first
        for wave in (start, obs.paid - start, work - obs.paid):
            assert wave.min() >= 0 and wave.sum() < 10_000_000 and wave @ widths <= 4_700_000_000
        for s, w in zip(series, work):
            key = (s.molecule, base, int(w))
            if key not in checked:
                before = s.delivered(base)
                assert np.array_equal(before, s.delivered(w)[: len(before)])
                checked.add(key)
        return int((work >= hits).sum()), balance + change, jobs

    return act


def trial(task):
    name, rep = task
    meta = pd.read_csv(DATA / (name + ".csv"))
    laws = forecast(meta[["ne", "no"]].to_numpy(), QUOTA)
    stem = "recourse_comparison" if name in DEVELOPMENT else "recourse_" + name
    old = read(stem).query('volume==@name and target==@QUOTA and method=="primary" and rep==@rep')
    rows, checks = [], []
    checked = set()
    for base in BASES:
        samples, hits, widths = dataset(name, base, rep)
        index = old[old.base == base].set_index("arrival")
        groups = np.array_split(np.arange(len(meta)), 3)
        for timed in (False, True):
            actions = [
                create(
                    [samples[i] for i in group],
                    widths[group],
                    base,
                    laws.subset(group),
                    hits[group],
                    checked,
                )
                for group in groups
            ]
            for order in ORDER:
                label = "-".join(map(str, order))
                ref = index.loc[label]
                jobs, filled, balance = 0, 0, FEE_US
                for pos, i in enumerate(order):
                    got, balance, calls = actions[i](balance, 2 - pos, jobs - pos, timed)
                    jobs += calls
                    filled += got
                spent = ref.cap - balance / 1.0e6
                assert ref.reference <= filled <= ref.best and spent <= ref.cap and 3 <= jobs <= 9
                if not timed:
                    assert (
                        ref.filled == filled
                        and jobs == ref.jobs
                        and abs(spent - ref.spent) < 1.0e-7
                    )
                rows.append(
                    dict(
                        volume=name,
                        base=base,
                        rep=rep,
                        arrival=label,
                        method="clock" if timed else "primary",
                        reference=ref.reference,
                        once=ref.once,
                        best=ref.best,
                        filled=filled,
                        spent=spent,
                        cap=ref.cap,
                        jobs=jobs,
                        covered=int(balance >= allowance()[jobs - 3]),
                    )
                )
    lookup = {s.molecule: s for s in samples}
    for mol, base, w in sorted(checked):
        sample = lookup[mol]
        got = sample.validate(w, 9127 + rep, QUOTA)
        assert got >= len(sample.delivered(base)) and (w >= base or got == QUOTA)
        checks.append(dict(volume=name, rep=rep, base=base, molecule=mol, work=w, delivered=got))
    return rows, checks


def main(pilot):
    verify()
    print("allowances", allowance() / 1.0e6, flush=True)
    if pilot:
        results = [trial((name, 0)) for name in DEVELOPMENT]
    else:
        with ProcessPoolExecutor(3) as pool:
            results = list(pool.map(trial, [(v, r) for v in NEW for r in range(12)]))
    df, checks = [pd.DataFrame([row for part in results for row in part[i]]) for i in (0, 1)]
    fields = ["volume", "method", "base"]
    out = df.groupby(fields)[
        ["reference", "once", "best", "filled", "spent", "cap", "jobs", "covered"]
    ].mean()
    print(out.round(4).to_string(), flush=True)
    if pilot:
        return
    timing = pd.concat(
        [elapsed(group).assign(method=label) for label, group in df.groupby("method")]
    )
    previous = read("recourse_timing")
    prior = timing[timing.method == "primary"].drop(columns="method")
    pd.testing.assert_frame_equal(prior.reset_index(drop=True), previous)
    assert len(df) == 864 and len(timing) == 72
    clock = timing.groupby(fields)[["saved_s", "faster", "more", "both"]].mean()
    report = out.join(clock)
    by = ["base", "method"]
    summary = (
        report[["reference", "once", "best", "filled", "spent", "cap", "jobs", "saved_s"]]
        .groupby(level=by)
        .sum()
    )
    summary[["faster", "more", "both", "covered"]] = (
        report[["faster", "more", "both", "covered"]].groupby(level=by).mean()
    )
    summary["fixed_s"] = summary.cap - 3 * FEE_US / 1.0e6
    summary["growth_pct"] = 100 * (summary.filled / summary.reference - 1)
    print(summary.round(4).to_string())
    save(df, "quota_wall_paths")
    save(checks, "quota_wall_checks")
    save(timing, "quota_wall_timing")
    save(report.reset_index(), "quota_wall_streams")
    save(summary.reset_index(), "quota_wall_summary")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["pilot", "full"])
    main(cli.parse_args().stage == "pilot")
