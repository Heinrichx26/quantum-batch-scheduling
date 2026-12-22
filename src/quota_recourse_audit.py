"""Independent upper-bound audit and elapsed-time transfer for frozen streams.

Use each disjoint stream once. Within a stream keep all arrival orders and
histogram shuffles paired. Delay scenarios come from consecutive nine-job
windows of the six held-out calculations on the same backend; each calculation
has equal weight. One second per batch is an explicit planning allowance.
"""

import argparse
from itertools import permutations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from publication_data import save
from quota_audit import read
from quota_credit import path_limits
from quota_distinct import DATA
from quota_molecules import first_discoveries
from quota_recourse_test import KEY, NEW, verify
from quota_turnaround import DEVICE, PLANNING, split_clock
from study_config import FINAL, STAGES

FEE = 2_000_000
UNIT = 350


def audit_one(name, smoke):
    meta = pd.read_csv(DATA / (name + ".csv"))
    data = read("recourse_" + name)
    checks = read("recourse_" + name + "_checks")
    assert not data.duplicated(KEY + ["method"]).any()
    assert data.filled.between(data.reference, data.best).all() and data.spent.le(data.cap).all()
    assert data.groupby(KEY)[["reference", "once", "best", "cap"]].nunique().eq(1).all().all()
    assert ((checks.work >= checks.base) | checks.delivered.eq(checks.target)).all()
    assert (checks.work <= 2 * checks.base).all() and checks.delivered.ge(checks.before).all()
    groups = np.array_split(np.arange(len(meta)), 3)
    rows = []
    for rep in range(1 if smoke else 12):
        times = [first_discoveries(row, rep) for row in meta.itertuples()]
        records = checks[checks.rep == rep]
        lookup = dict(zip(meta.molecule, times))
        for row in records.itertuples():
            hit = lookup[row.molecule]
            assert min(row.target, hit.searchsorted(row.work, side="right")) == row.delivered
            assert min(row.target, hit.searchsorted(row.base, side="right")) == row.before
        direct = data[(data.rep == rep) & data.method.eq("primary")]
        assert len(direct) == 60
        for (base, target), part in direct.groupby(["base", "target"]):
            t = np.array([s[target - 1] if len(s) >= target else 1500001 for s in times])
            reference = int((t <= base).sum())
            extra = np.sort(t[(t > base) & (t <= 2 * base)] - base)
            once = reference + int((extra.cumsum() * UNIT <= FEE).sum())
            costs = np.zeros((3, len(t) + 1), np.int64)
            sizes = np.zeros(3, np.int64)
            release = np.zeros(3, np.int64)
            for i, ids in enumerate(groups):
                h = t[ids]
                prices = np.sort(h[(h > base) & (h <= 2 * base)] - base)
                sizes[i] = len(prices)
                costs[i, 1 : 1 + len(prices)] = prices.cumsum() * UNIT
                release[i] = np.maximum(base - h, 0).sum() * UNIT
            assert part.reference.eq(reference).all() and part.once.eq(once).all()
            assert part.cap.eq((len(t) * base * UNIT + 4 * FEE) / 1e6).all()
            for seq in permutations(range(3)):
                order = "-".join(map(str, seq))
                best, _ = path_limits(np.array(seq), costs, sizes, release, FEE, FEE)
                assert part[part.arrival.eq(order)].best.item() == reference + best
            rows.append(
                dict(
                    volume=name,
                    rep=rep,
                    base=base,
                    target=target,
                    paths=len(part),
                    checks=len(records[(records.base == base) & (records.target == target)]),
                    reference=reference,
                    once=once,
                    attainable=reference + len(extra),
                    best=part.best.mean(),
                    filled=part.filled.mean(),
                    wins=(part.filled > reference).sum(),
                    ties=(part.filled == reference).sum(),
                    exact=(part.filled == part.best).sum(),
                )
            )
    return pd.DataFrame(rows), data


def elapsed(records):
    test = next(test for backend, _, test in split_clock() if backend == DEVICE)
    rows = []
    for run, windows in test:
        excess = np.r_[windows[0, :2], windows[:, 2]]
        np.testing.assert_array_equal(sliding_window_view(excess, 3), windows)
        clock = sliding_window_view(excess, 9).cumsum(1)
        for (name, base), g in records.groupby(["volume", "base"]):
            budget = g.cap.to_numpy() - FEE / 1e6
            jobs = g.jobs.to_numpy().astype(int)
            assert jobs.min() >= 3 and jobs.max() <= 9
            additional = clock[:, jobs - 1] - clock[:, 2:3] + 3 * PLANNING
            savings = budget - g.spent.to_numpy() - additional
            more = g.filled.gt(g.reference).to_numpy()
            rows.append(
                dict(
                    volume=name,
                    base=base,
                    run=run,
                    windows=len(clock),
                    saved_s=savings.mean(),
                    faster=(savings > 0).mean(),
                    more=more.mean(),
                    both=((savings > 0) & more).mean(),
                    worst_s=savings.min(),
                )
            )
    return pd.DataFrame(rows)


def main(smoke):
    verify()
    names = NEW[:1] if smoke else NEW
    historical = pd.concat([pd.read_csv(DATA / (k + ".csv")) for k in STAGES + (FINAL,) + names])
    assert historical.molecule.is_unique and historical.n.eq(1500000).all()
    results = [audit_one(k, smoke) for k in names]
    checks, raw = [pd.concat([t[i] for t in results], ignore_index=True) for i in (0, 1)]
    primary = raw.query('target==2000 and method=="primary"')
    timing = elapsed(primary)
    table = pd.concat([read("recourse_" + k + "_summary") for k in names], ignore_index=True)
    by = ["base", "target", "method"]
    group = table.groupby(by)
    total = group[["n", "reference", "once", "best", "filled", "spent", "cap", "jobs"]].sum()
    total[["win", "loss", "blocked", "at_best"]] = group[
        ["win", "loss", "blocked", "at_best"]
    ].mean()
    total["fixed_s"] = total.cap - len(names) * FEE / 1e6
    total["saving_pct"] = 100 * (1 - total.spent / total.fixed_s)
    total["growth_pct"] = (
        100 * (total.filled - total.reference) / total.reference.replace(0, np.nan)
    )
    total["opportunity_pct"] = (
        100 * (total.filled - total.reference) / (total.best - total.reference).replace(0, np.nan)
    )
    total = total.reset_index()
    print(checks[["paths", "checks"]].sum().to_dict(), "unique records", len(historical))
    print(
        total.query("target==2000")[["base", "method", "filled", "spent", "blocked", "win", "loss"]]
        .round(4)
        .to_string(index=False)
    )
    print(total.query('method=="primary"').round(4).to_string(index=False))
    print(
        timing.groupby(["volume", "base"])[["windows", "saved_s", "faster", "more", "both"]]
        .mean()
        .round(4)
    )
    if not smoke:
        assert len(checks) == len(names) * 120 and checks.paths.sum() == 2160
        save(checks, "quota_recourse_audit")
        save(timing, "quota_recourse_timing")
        save(total, "quota_recourse_summary")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["pilot", "full"])
    main(cli.parse_args().stage == "pilot")
