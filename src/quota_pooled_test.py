"""Paired sensitivity to the pooled opening on all grouping interventions.

The original policy and archived output are retained on every path. New
openings affect a decision only when the next fee is at risk. Use the same
post-observation solver as the nominal optimization controls, with reserves.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from publication_data import save
from quota_audit import read
from quota_batch_mix import layouts
from quota_distinct import DATA, QUOTA
from quota_duration import FEE_US, FLAT
from quota_nominal_replay import operation
from quota_pooled_opening import check, opening
from quota_recourse import action_for, forecast
from quota_recourse_test import DEVELOPMENT, NEW, verify
from quota_rollup import forward
from quota_stream import dataset
from quota_threshold import execute
from study_config import BASES, ORDER


def groups(meta, rep, development):
    if development:
        ids = np.arange(len(meta))
        order = np.random.default_rng([60197, rep]).permutation(ids)
        yield "archive", ids
        yield "random", order
        yield "width", order[np.argsort(meta.no.to_numpy()[order], kind="stable")]
    else:
        yield from layouts(meta, rep)


def fallback(standard, alternative):
    def act(balance, mode, last, remaining):
        if not last and FEE_US <= balance < 2 * FEE_US:
            return alternative(balance, "reserve", last, remaining)
        return standard(balance, "primary", last, remaining)

    return act


def evaluate(meta, samples, blocks, law, times, base, checked):
    widths = 2 * meta.no.to_numpy()
    idx = np.concatenate(blocks)
    cap = len(idx) * base * FLAT + 4 * FEE_US
    fixed = int((times[idx] <= base).sum())
    prices, releases, controls, plans = [], [], [], []
    switches = 0
    for ids in blocks:
        series = [samples[i] for i in ids]
        hits = times[ids]
        local = law.subset(ids)
        prices.append(np.sort(hits[(hits > base) & (hits <= 2 * base)] - base) * FLAT)
        releases.append(int(np.maximum(0, base - hits).sum()) * FLAT)
        regular = action_for(series, widths[ids], base, QUOTA, local, hits, checked, "primary")
        controls.append(regular)
        proposal = opening(local, base)
        if proposal is None:
            plans.append(regular)
        else:
            assert proposal["risk"] <= 1 / 6
            other = operation(series, widths[ids], base, proposal, hits, checked)
            plans.append(fallback(regular, other))
            switches += 1
    upper = fixed + forward(ORDER, [np.r_[0, p.cumsum()] for p in prices], releases, FEE_US)
    original = execute(ORDER, controls, prices, "primary", cap, known_horizon=True)
    pooled = execute(ORDER, plans, prices, "primary", cap, known_horizon=True)
    for result in (original, pooled):
        assert np.all(result["filled"] >= fixed) and np.all(result["improved"] <= upper)
        assert np.all(result["spent"] <= cap / 1.0e6)
    for j, seq in enumerate(ORDER):
        yield dict(
            arrival="-".join(map(str, seq)),
            base=base,
            reference=fixed,
            best=upper[j],
            primary=original["filled"][j],
            primary_s=original["spent"][j],
            eligible=switches,
            filled=pooled["filled"][j],
            spent=pooled["spent"][j],
            jobs=pooled["jobs"][j],
            blocked=int(pooled["skipped"][j] > 0),
        )


def trial(task):
    rep, development = task
    names = DEVELOPMENT if development else NEW
    parts = [pd.read_csv(DATA / (name + ".csv")) for name in names]
    meta = pd.concat(parts, ignore_index=True)
    samples = [s for name in names for s in dataset(name, BASES[0], rep)[0]]
    assert meta.molecule.is_unique and meta.molecule.tolist() == [s.molecule for s in samples]
    law = forecast(meta[["ne", "no"]].to_numpy(), QUOTA)
    times = np.array([s.first[QUOTA - 1] if len(s.first) >= QUOTA else 1500001 for s in samples])
    boundaries = np.cumsum([len(p) for p in parts])[:-1]
    rows, checks, checked = [], [], set()
    for label, order in groups(meta, rep, development):
        for stream, ids in enumerate(np.split(order, boundaries)):
            blocks = np.array_split(ids, 3)
            for base in BASES:
                cases = evaluate(meta, samples, blocks, law, times, base, checked)
                rows.extend(dict(layout=label, stream=stream, rep=rep, **row) for row in cases)
    lookup = {s.molecule: s for s in samples}
    unique = {(key[0], key[1], key[-1]) for key in checked}
    for molecule, base, work in sorted(unique):
        sample = lookup[molecule]
        got = sample.validate(work, 8670 + rep, QUOTA)
        assert got >= len(sample.delivered(base)) and (work >= base or got == QUOTA)
        checks.append(dict(rep=rep, molecule=molecule, base=base, work=work, delivered=got))
    return rows, checks


def main(stage):
    verify()
    development = stage != "full"
    pilot = stage == "pilot"
    check(16 if pilot else 512)
    if pilot:
        results = [trial((0, True))]
    else:
        with ProcessPoolExecutor(3) as pool:
            results = list(pool.map(trial, [(rep, development) for rep in range(12)]))
    df, checks = [pd.DataFrame([r for output in results for r in output[i]]) for i in (0, 1)]
    key = ["stream", "layout", "rep", "arrival", "base"]
    assert not df.duplicated(key).any()
    if not development:
        old = read("batch_mix")
        frozen = old[old.method == "primary"].rename(
            columns={"filled": "primary", "spent": "primary_s"}
        )
        fields = ["reference", "best", "primary", "primary_s"]
        pd.testing.assert_frame_equal(
            df.set_index(key)[fields].sort_index(),
            frozen.set_index(key)[fields].sort_index(),
            check_dtype=False,
        )
        greedy = old[old.method == "greedy"].rename(
            columns={"filled": "greedy", "spent": "greedy_s"}
        )
        df = df.merge(greedy[key + ["greedy", "greedy_s"]], on=key, validate="one_to_one")
        assert len(df) == 2160
    by = ["base", "layout"]
    metrics = ["reference", "best", "primary", "filled", "primary_s", "spent", "eligible"]
    if not development:
        metrics.extend(["greedy", "greedy_s"])
    table = df.groupby(by)[metrics].mean() * df.stream.nunique()
    for column, values in [("win", df.filled > df.primary), ("loss", df.filled < df.primary)]:
        table[column] = values.groupby([df[k] for k in by]).sum()
    print(table.round(4).to_string(), flush=True)
    if not pilot:
        stem = "quota_pooled_" + stage
        save(df, stem + "_paths")
        save(checks, stem + "_checks")
        save(table.reset_index(), stem + "_summary")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["pilot", "development", "full"])
    main(cli.parse_args().stage)
