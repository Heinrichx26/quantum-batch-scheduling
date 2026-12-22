"""Decompose device use into early releases, top-ups and launches per stream.

Reconstruct decisions from the logged starting balances and the counters
of the purchased prefixes. Check every batch against the metered replay.
Report sums of the three within-stream means, counting each request once.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from publication_data import save
from quota_audit import read
from quota_distinct import DATA, QUOTA
from quota_duration import FEE_US, FLAT
from quota_online import schedule
from quota_recourse_test import NEW
from quota_stream import dataset
from quota_wall_clock import allowance
from study_config import BASES, ORDER


def purchase(block, features, batch, previous):
    clock = allowance()[previous:] if batch.method == "clock" else None
    policy = schedule(
        features,
        batch.base,
        batch.balance,
        2 - batch.step,
        capped=batch.method == "capped",
        clock=clock,
    )
    paid = np.zeros(len(block), dtype=np.int64)
    change = next(policy)
    waves = 0
    while True:
        assert np.all(change >= 0) and np.any(change > 0)
        paid += change
        waves += 1
        assert waves <= batch.jobs and (paid <= 2 * batch.base).all()
        counts = [sample.counts(w) for sample, w in zip(block, paid)]
        seen = np.array([np.count_nonzero(c) for c in counts])
        single = np.array([np.count_nonzero(c == 1) for c in counts])
        try:
            change = policy.send((seen, single))
        except StopIteration:
            break
    assert waves == batch.jobs and (seen >= QUOTA).sum() == batch.filled
    charge = int(FLAT * paid.sum() + FEE_US * waves)
    assert charge == round(batch.spent * 1.0e6)
    assert batch.balance + batch.n * batch.base * FLAT + FEE_US - charge == batch.after
    return paid


def replay(part):
    name, rep = part.volume.iloc[0], part.rep.iloc[0]
    meta = pd.read_csv(DATA / (name + ".csv"))
    features = meta[["ne", "no"]].to_numpy()
    blocks = np.array_split(np.arange(len(meta)), 3)
    series = dataset(name, BASES[0], rep)[0]
    rows = []
    for (method, base, arrival), path in part.groupby(["method", "base", "arrival"]):
        previous = 0
        for batch in path.sort_values("step").itertuples():
            ids = blocks[batch.batch]
            samples = [series[i] for i in ids]
            paid = purchase(samples, features[ids], batch, previous)
            previous += batch.jobs - 1
            for sample, w in zip(samples, paid):
                before = sample.delivered(base)
                after = sample.delivered(w)
                assert w >= base or len(after) == QUOTA
                assert np.array_equal(before, after[: len(before)])
                rows.append(
                    dict(
                        volume=name,
                        rep=rep,
                        arrival=arrival,
                        step=batch.step,
                        base=base,
                        method=method,
                        molecule=sample.molecule,
                        paid=w,
                        before=len(before),
                        after=len(after),
                        reachable=int(sample.new(2 * base) >= QUOTA),
                    )
                )
    return rows


def summarize(data, batches):
    fixed = data.before == QUOTA
    complete = data.after == QUOTA
    data["reference"] = fixed.astype(int)
    data["filled"] = complete.astype(int)
    data["new_full"] = (complete & ~fixed).astype(int)
    data["improved_partial"] = ((data.after > data.before) & ~complete).astype(int)
    data["extra_states"] = data.after - data.before
    data["returned"] = (data.paid < data.base).astype(int)
    data["topped"] = (data.paid > data.base).astype(int)
    data["released_s"] = (data.base - data.paid).clip(lower=0) * FLAT / 1.0e6
    data["topup_s"] = (data.paid - data.base).clip(lower=0) * FLAT / 1.0e6
    data["completed_topup_s"] = data.topup_s * data.new_full
    assert data.extra_states.ge(0).all() and data.filled.le(data.reachable).all()
    assert not data.duplicated(["base", "method", "rep", "arrival", "molecule"]).any()
    by = ["base", "method", "volume", "rep", "arrival"]
    metrics = [
        "reference",
        "filled",
        "new_full",
        "reachable",
        "improved_partial",
        "before",
        "after",
        "extra_states",
        "returned",
        "topped",
        "released_s",
        "topup_s",
        "completed_topup_s",
    ]
    flow = data.groupby(by)[metrics].sum()
    flow["fixed_s"] = (
        ((batches.n * batches.base * FLAT + FEE_US) / 1.0e6).groupby([batches[k] for k in by]).sum()
    )
    flow["spent_s"] = batches.groupby(by).spent.sum()
    flow["extra_launch_s"] = (batches.groupby(by).jobs.sum() - 3) * FEE_US / 1.0e6
    flow["saved_s"] = flow.released_s - flow.topup_s - flow.extra_launch_s
    np.testing.assert_allclose(flow.saved_s, flow.fixed_s - flow.spent_s, rtol=0, atol=1.0e-7)
    summary = flow.groupby(level=by[:3]).mean().groupby(level=by[:2]).sum()
    summary["states_growth_pct"] = 100 * summary.extra_states / summary.before
    summary["topup_success_pct"] = 100 * summary.new_full / summary.topped
    summary["fixed_s_per_full"] = summary.fixed_s / summary.reference
    summary["spent_s_per_full"] = summary.spent_s / summary.filled
    summary["s_per_full_cut_pct"] = 100 * (1 - summary.spent_s_per_full / summary.fixed_s_per_full)
    return summary.reset_index()


def main(pilot):
    batches = read("live_batches")
    if pilot:
        batches = batches[batches.rep == 0]
    assert set(batches.volume) == set(NEW)
    tasks = [part for _, part in batches.groupby(["volume", "rep"])]
    with ProcessPoolExecutor(max_workers=min(3, len(tasks))) as pool:
        data = pd.DataFrame([r for rows in pool.map(replay, tasks) for r in rows])
    assert len(data) == batches.n.sum()
    result = summarize(data, batches)
    print(result.round(4).to_string(index=False), flush=True)
    if pilot:
        return
    assert len(data) == 92 * 12 * len(ORDER) * len(BASES) * 3
    expected = read("break_even")
    fields = ["base", "method"]
    compared = result.merge(expected, on=fields, validate="one_to_one")
    assert len(compared) == len(result) == len(expected)
    np.testing.assert_allclose(compared.filled_x, compared.filled_y)
    np.testing.assert_allclose(compared.spent_s, compared.spent)
    save(data, "quota_delivery_ledger")
    save(result, "quota_delivery_flows")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["pilot", "full"])
    main(cli.parse_args().stage == "pilot")
