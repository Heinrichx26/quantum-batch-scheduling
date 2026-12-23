"""Audit the generator with a metered in-memory replay of disjoint response slices.

Timing includes tallying accepted opaque configuration IDs and making decisions.
File I/O, histogram permutation, delivery verification and network time are out
of scope. A prewarmed single worker executes each request stream from scratch.
"""

import argparse
from time import perf_counter_ns

import numpy as np
import pandas as pd

from publication_data import save
from quota_audit import read
from quota_distinct import DATA, QUOTA
from quota_duration import FEE_US, FLAT
from quota_online import schedule
from quota_recourse_test import DEVELOPMENT, NEW, verify
from quota_stream import dataset
from quota_wall_clock import allowance
from study_config import BASES, ORDER


def respond(samples, paid, due):
    packets = []
    for s, start, end in zip(samples, paid, due):
        a, b = s.shots.searchsorted([start, end], side="right")
        identifiers = s.ids[a:b].copy()
        assert len(identifiers) <= end - start
        packets.append(identifiers)
    return packets


def serve(samples, features, base, balance, remaining, method, extra, *, controller=None):
    n = len(samples)
    clock = allowance()[extra:] if method == "clock" else None
    due = np.zeros(n, dtype=int)
    received = [np.empty(0, dtype=np.int64) for _ in range(n)]
    seen, singleton = due.copy(), due.copy()
    start = perf_counter_ns()
    if controller is None:
        process = schedule(features, base, balance, remaining, capped=method == "capped", clock=clock)
    else:
        process = controller(features, base, balance, remaining)
    jobs, cpu = 0, 0
    increment = next(process)
    while True:
        cpu += perf_counter_ns() - start
        jobs += 1
        paid = due.copy()
        assert 1 <= jobs <= 3 and (increment >= 0).all()
        assert (
            0 < increment.sum() < 10_000_000 and increment @ (features[:, 1] * 2) <= 4_700_000_000
        )
        due += increment
        assert (due <= 2 * base).all()
        # Check affordability even if the just-authorized wave returns no new state.
        floor = np.where(seen >= QUOTA, due, np.maximum(due, base))
        liability = int(np.any(floor > due))
        assert (jobs - 1 + liability) * FEE_US + (floor.sum() - n * base) * FLAT <= balance
        packets = respond(samples, paid, due)
        start = perf_counter_ns()
        for i, ids in enumerate(packets):
            if len(ids):
                received[i] = np.concatenate((received[i], ids))
                _, counts = np.unique(received[i], return_counts=True)
                seen[i] = len(counts)
                singleton[i] = np.count_nonzero(counts == 1)
        reply = (seen.copy(), singleton.copy())
        try:
            increment = process.send(reply)
        except StopIteration:
            cpu += perf_counter_ns() - start
            break
    assert ((due >= base) | (seen >= QUOTA)).all()
    for s, amount, data in zip(samples, due, received):
        order = np.sort(np.unique(data, return_index=True)[1])[:QUOTA]
        actual = data[order]
        expected = s.delivered(base)
        np.testing.assert_array_equal(actual[: len(expected)], expected)
        np.testing.assert_array_equal(actual, s.delivered(amount))
    spent = int(due.sum() * FLAT + jobs * FEE_US)
    outgoing = int(balance + n * base * FLAT + FEE_US - spent)
    assert outgoing >= 0
    return int((seen >= QUOTA).sum()), jobs, outgoing, spent, cpu / 1.0e6


def replay(name, rep, pilot):
    meta = pd.read_csv(DATA / (name + ".csv"))
    features = meta[["ne", "no"]].to_numpy()
    blocks = np.array_split(np.arange(len(meta)), 3)
    series = dataset(name, BASES[0], rep)[0]
    assert [s.molecule for s in series] == meta.molecule.tolist()
    for base in BASES:
        for seq in ORDER[:2] if pilot else ORDER:
            for method in ("primary", "clock", "capped"):
                balance, extra = FEE_US, 0
                for step, batch in enumerate(seq):
                    ids = blocks[batch]
                    samples = [series[i] for i in ids]
                    got, jobs, after, spend, ms = serve(
                        samples, features[ids], base, balance, 2 - step, method, extra
                    )
                    yield dict(
                        volume=name,
                        rep=rep,
                        base=base,
                        arrival="-".join(map(str, seq)),
                        method=method,
                        batch=batch,
                        step=step,
                        n=len(ids),
                        balance=balance,
                        filled=got,
                        jobs=jobs,
                        after=after,
                        spent=spend / 1.0e6,
                        cpu_ms=ms,
                    )
                    extra += jobs - 1
                    balance = after


def main(pilot):
    verify()
    allowance()
    warmup = list(replay(DEVELOPMENT[0], 0, True))
    if pilot:
        rows = warmup + list(replay(DEVELOPMENT[1], 0, True))
    else:
        rows = []
        for name in NEW:
            for rep in range(12):
                rows.extend(replay(name, rep, False))
            print(name, len(rows), flush=True)
    df = pd.DataFrame(rows)
    keys = ["volume", "base", "rep", "arrival", "method"]
    assert not df.duplicated(keys + ["step"]).any()
    fields = ["filled", "spent", "jobs"]
    totals = df.groupby(keys)[fields].sum().sort_index()
    if pilot:
        reference = read("recourse_comparison").query('target==@QUOTA and method=="primary"')
        actual = totals.query('method=="primary"')
    else:
        updated = read("renewal_full_paths").query('method=="capped" and layout=="archive"').copy()
        updated["volume"] = updated.stream.astype(int).map(dict(enumerate(NEW)))
        reference = pd.concat([read("wall_paths"), updated], ignore_index=True)
        actual = totals
        assert len(df) == 3888 and len(actual) == len(reference) == 1296
    expected = reference.set_index(keys).loc[actual.index, fields]
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, atol=1.0e-7, rtol=0.0)
    timing = df.groupby(["base", "method"]).cpu_ms.agg(["size", "mean", "median", "max"])
    timing["p95"] = df.groupby(["base", "method"]).cpu_ms.quantile(0.95)
    timing["p99"] = df.groupby(["base", "method"]).cpu_ms.quantile(0.99)
    timing["over_1s"] = (df.cpu_ms > 1000).groupby([df.base, df.method]).sum()
    print(timing.round(3).to_string(), flush=True)
    if not pilot:
        save(df, "quota_live_batches")
        save(timing.reset_index(), "quota_live_timing")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["pilot", "full"])
    main(cli.parse_args().stage == "pilot")
