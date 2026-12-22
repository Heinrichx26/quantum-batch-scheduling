"""Sensitivity to which requests arrive together, conditional on the 92 records.

Each randomization keeps the exact 3 x 3 batch sizes and fees. Within a
permutation keep the same histories, records, perturbations and arrival
orders for all controls. Reordering is a workload intervention. The online
scheduler sees only one incoming group at a time. Reuses of the 92 records
do not create additional independent observations.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from publication_data import save
from quota_audit import read
from quota_distinct import DATA, QUOTA
from quota_duration import FEE_US, FLAT
from quota_recourse import action_for, forecast
from quota_recourse_test import NEW, verify
from quota_rollup import forward
from quota_stream import dataset
from quota_threshold import execute
from study_config import BASES, ORDER


def layouts(meta, rep):
    ids = np.arange(len(meta))
    yield "archive", ids
    random = np.random.default_rng([60197, rep]).permutation(ids)
    yield "random", random
    chem = pd.read_csv(DATA.parent / "molecules_info.csv").set_index("ID")["Molecule class"]
    labels = chem.loc[meta.molecule].to_numpy()
    assert len(np.unique(labels)) == 16
    yield "chemistry", random[np.argsort(labels[random], kind="stable")]
    ranked = random[np.argsort(meta.no.to_numpy()[random], kind="stable")]
    yield "width", ranked
    yield "interleaved", np.concatenate([ranked[i::9] for i in [2, 3, 4, 5, 6, 7, 0, 1, 8]])


def replay(meta, samples, work, base, layout, rep):
    n = len(meta)
    sizes = [10, 10, 10, 10, 10, 10, 11, 11, 10]
    assert sum(sizes) == len(work) == n and np.array_equal(np.sort(work), np.arange(n))
    groups = np.split(work, np.cumsum(sizes)[:-1])
    laws = forecast(meta[["ne", "no"]].to_numpy(), QUOTA)
    widths = 2 * meta.no.to_numpy()
    times = np.array([s.first[QUOTA - 1] if len(s.first) >= QUOTA else 1500001 for s in samples])
    rows, checked = [], set()
    for stream, volume in enumerate(NEW):
        part = groups[3 * stream : 3 * (stream + 1)]
        ids = np.concatenate(part)
        cap = len(ids) * base * FLAT + 4 * FEE_US
        ref = int((times[ids] <= base).sum())
        actions = {m: [] for m in ("primary", "greedy", "half")}
        prices, release = [], []
        for block in part:
            t = times[block]
            prices.append(np.sort(t[(t > base) & (t <= 2 * base)] - base) * FLAT)
            release.append(int(np.maximum(0, base - t).sum()) * FLAT)
            for mode in actions:
                actions[mode].append(
                    action_for(
                        [samples[i] for i in block],
                        widths[block],
                        base,
                        QUOTA,
                        laws.subset(block),
                        t,
                        checked,
                        mode,
                    )
                )
        once = ref + (np.sort(np.concatenate(prices)).cumsum() <= FEE_US).sum()
        upper = ref + forward(ORDER, [np.r_[0, p.cumsum()] for p in prices], release, FEE_US)
        for method, acts in actions.items():
            result = execute(ORDER, acts, prices, method, cap, known_horizon=True)
            assert np.all(result["filled"] >= ref) and np.all(result["improved"] <= upper)
            assert np.all(result["spent"] <= cap / 1.0e6)
            for j, order in enumerate(ORDER):
                rows.append(
                    dict(
                        layout=layout,
                        stream=stream,
                        rep=rep,
                        base=base,
                        arrival="-".join(map(str, order)),
                        method=method,
                        reference=ref,
                        once=once,
                        best=upper[j],
                        filled=result["filled"][j],
                        spent=result["spent"][j],
                        fixed_s=(cap - FEE_US) / 1.0e6,
                        blocked=int(result["skipped"][j] > 0),
                        jobs=result["jobs"][j],
                    )
                )
    return rows


def trial(rep):
    meta = pd.concat([pd.read_csv(DATA / (v + ".csv")) for v in NEW], ignore_index=True)
    samples = [s for v in NEW for s in dataset(v, BASES[0], rep)[0]]
    assert meta.molecule.is_unique and list(meta.molecule) == [s.molecule for s in samples]
    rows = []
    for label, work in layouts(meta, rep):
        for base in BASES:
            rows.extend(replay(meta, samples, work, base, label, rep))
    print("checked", rep, len(rows), flush=True)
    return rows


def main(pilot):
    verify()
    if pilot:
        df = pd.DataFrame(trial(0))
    else:
        with ProcessPoolExecutor(3) as pool:
            df = pd.DataFrame([r for part in pool.map(trial, range(12)) for r in part])
    archive = df[df.layout == "archive"]
    saved = pd.concat([read("recourse_" + v).assign(stream=j) for j, v in enumerate(NEW)])
    saved = saved[saved.method.isin(df.method) & saved.rep.isin(df.rep) & saved.target.eq(QUOTA)]
    keys = ["base", "stream", "arrival", "rep", "method"]
    fields = ["reference", "once", "best", "filled", "spent", "jobs", "blocked"]
    pd.testing.assert_frame_equal(
        archive.set_index(keys)[fields].sort_index(),
        saved.set_index(keys)[fields].sort_index(),
        check_dtype=False,
    )
    group = ["base", "layout", "method"]
    per_rep = (
        df.groupby(group + ["rep"])[
            ["reference", "once", "best", "filled", "fixed_s", "spent", "jobs"]
        ].sum()
        / 6
    )
    summary = per_rep.groupby(group).mean()
    summary["blocked"] = df.groupby(group).blocked.mean()
    summary["growth_pct"] = 100 * (summary.filled / summary.reference - 1)
    summary["saving_pct"] = 100 * (1 - summary.spent / summary.fixed_s)
    summary["above_once"] = (per_rep.filled > per_rep.once).groupby(level=group).sum()
    summary = summary.reset_index()
    print(summary[summary.method == "primary"].round(3).to_string(index=False))
    if not pilot:
        assert len(df) == 6480 and not df.duplicated(keys + ["layout"]).any()
        save(df, "quota_batch_mix")
        save(summary, "quota_batch_mix_summary")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["pilot", "full"])
    main(cli.parse_args().stage == "pilot")
