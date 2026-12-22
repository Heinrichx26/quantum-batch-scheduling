"""Initial grant sensitivity of the sealed controller and the two exact frontiers.

Evaluate each grant on the same stream. A universally safe single call must
prepay B for every request. Its cheapest pathwise match is obtained by buying
the k smallest positive hitting-time gaps, even across batches, because the
entire additional authorization is available before the first arrival.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from publication_data import save
from quota_audit import read
from quota_credit import needed
from quota_distinct import DATA
from quota_duration import FEE_US, FLAT
from quota_recourse import TARGETS, action_for, forecast
from quota_recourse_test import NEW, verify
from quota_rollup import forward
from quota_stream import dataset
from quota_threshold import execute
from study_config import BASES, ORDER

GRANTS = (0, FEE_US - 1, FEE_US, 2 * FEE_US, 3 * FEE_US, 4 * FEE_US, 6 * FEE_US)


def frontier(order, costs, releases):
    values = np.zeros(1, np.int64)
    for stage in order[::-1]:
        series = costs[stage]
        merged = np.full(len(values) + len(series) - 1, 1 << 60, np.int64)
        for k, cost in enumerate(series):
            for j, after in enumerate(values):
                start = needed(cost, releases[stage], FEE_US, after)
                merged[j + k] = min(merged[j + k], start)
        values = merged
    assert values[0] == 0 and (np.diff(values) >= 0).all()
    return values


def evaluate(meta, samples, target, base, name, rep, saved):
    features = meta[["ne", "no"]].to_numpy()
    widths = 2 * meta.no.to_numpy()
    law = forecast(features, target)
    hits = np.array([s.first[target - 1] if len(s.first) >= target else 1500001 for s in samples])
    fixed = int((hits <= base).sum())
    normal = len(meta) * base * FLAT + 3 * FEE_US
    actions, costs, releases, checked = [], [], [], set()
    for block in np.array_split(np.arange(len(meta)), 3):
        group = [samples[i] for i in block]
        h = hits[block]
        actions.append(
            action_for(group, widths[block], base, target, law.subset(block), h, checked, "primary")
        )
        supplements = np.sort(h[(h > base) & (h <= 2 * base)] - base) * FLAT
        costs.append(np.r_[0, supplements.cumsum()])
        releases.append(int(np.maximum(0, base - h).sum()) * FLAT)
    curves = [frontier(seq, costs, releases) for seq in ORDER]
    prices = [np.diff(c) for c in costs]
    once = np.r_[0, np.sort(np.concatenate(prices)).cumsum()]
    assert all((curve <= once).all() for curve in curves)
    reference = saved.query("base==@base and target==@target").set_index("arrival")
    rows = []
    for seed in GRANTS:
        cap = normal + seed
        run = execute(ORDER, actions, prices, "primary", cap, initial=seed, known_horizon=True)
        best = forward(ORDER, costs, releases, seed)
        single = once.searchsorted(seed, side="right") - 1
        for j, seq in enumerate(ORDER):
            label = "-".join(map(str, seq))
            curve = curves[j]
            assert best[j] == curve.searchsorted(seed, side="right") - 1
            assert best[j] >= single and (seed >= FEE_US or single == best[j])
            filled, spent = run["filled"][j], run["spent"][j]
            added = int(filled - fixed)
            assert 0 <= added <= best[j] and spent <= cap / 1.0e6
            if seed == FEE_US:
                record = reference.loc[label]
                assert (
                    record.filled == filled
                    and record.best == best[j] + fixed
                    and record.once == single + fixed
                )
                assert record.jobs == run["jobs"][j] and abs(record.spent - spent) < 1.0e-7
            rows.append(
                dict(
                    volume=name,
                    rep=rep,
                    arrival=label,
                    base=base,
                    target=target,
                    initial_us=seed,
                    reference=fixed,
                    once=single + fixed,
                    filled=filled,
                    best=best[j] + fixed,
                    reachable=fixed + len(once) - 1,
                    spent=spent,
                    fixed_s=normal / 1.0e6,
                    cap=cap / 1.0e6,
                    jobs=run["jobs"][j],
                    blocked=int(run["skipped"][j] > 0),
                    match_single_s=(normal + once[added]) / 1.0e6,
                    match_adaptive_s=(normal + curve[added]) / 1.0e6,
                    first_extra_s=curve[1] / 1.0e6 if len(curve) > 1 else np.nan,
                    all_extra_s=curve[-1] / 1.0e6,
                )
            )
    return rows


def trial(job):
    name, rep, pilot = job
    meta = pd.read_csv(DATA / (name + ".csv"))
    samples = dataset(name, BASES[0], rep)[0]
    assert list(meta.molecule) == [s.molecule for s in samples]
    saved = read("recourse_" + name).query('method=="primary" and rep==@rep')
    rows = []
    for target in (2000, 4000) if pilot else TARGETS:
        for base in BASES:
            rows.extend(evaluate(meta, samples, target, base, name, rep, saved))
    return rows


def main(pilot):
    verify()
    if pilot:
        rows = trial((NEW[0], 0, True))
    else:
        jobs = [(v, r, False) for v in NEW for r in range(12)]
        with ProcessPoolExecutor(3) as pool:
            rows = [rec for part in pool.map(trial, jobs) for rec in part]
    df = pd.DataFrame(rows)
    by = ["base", "target", "initial_us"]
    assert not df.duplicated(by + ["volume", "rep", "arrival"]).any()
    metrics = [
        "reference",
        "once",
        "filled",
        "best",
        "reachable",
        "spent",
        "fixed_s",
        "cap",
        "jobs",
        "match_single_s",
        "match_adaptive_s",
    ]
    block = df.groupby(by + ["volume"])[metrics].mean()
    table = block.groupby(by).sum()
    table["over_once"] = (df.filled > df.once).groupby([df[x] for x in by]).sum()
    table["blocked"] = df.groupby(by).blocked.mean()
    table["additional_s"] = table.match_single_s - table.cap
    table["saving_pct"] = 100 * (1 - table.spent / table.match_single_s)
    table = table.reset_index()
    print(
        table.query("target in [2000,4000]")[
            by
            + [
                "once",
                "filled",
                "best",
                "reachable",
                "over_once",
                "blocked",
                "additional_s",
                "saving_pct",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    if not pilot:
        assert len(df) == 2160 * len(GRANTS)
        save(df, "quota_initial_balance")
        save(table, "quota_initial_summary")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["pilot", "full"])
    main(cli.parse_args().stage == "pilot")
