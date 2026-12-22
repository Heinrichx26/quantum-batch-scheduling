"""Upper bounds after relaxing the guarantee in the single-submission class.

Pool all three grants upfront, remove batch capacity limits and optimize each
realized stream separately. The free case also converts all three included
launches to shots. A deterministic comparator may reduce every prefix to a
common fraction of B. A randomized comparator need only retain deliveries
which the first B would have filled, with probability at least 1-delta per
request uniformly over exchangeable first-B populations. Each commitment is
conditional on the history at arrival. No commitment to partial outputs is
needed for the randomized bound.

For w < B the least retention is choose(w,Q)/choose(B,Q), attained on Q
singletons (designate one occurrence per state). Use the mean of these risks
instead of individual limits. This relaxation is valid for a fixed scored
path as well: condition the plans on the previous batches' returns before
integrating over their randomization. The risk frontier from quota_retention
then allows arbitrary correlated mixtures of allocations on that path.
"""

import argparse

import numpy as np
import pandas as pd

from publication_data import save
from quota_audit import read
from quota_distinct import DATA, QUOTA
from quota_duration import FEE_US, FLAT
from quota_molecules import first_discoveries
from quota_recourse_test import DEVELOPMENT, NEW, verify
from quota_retention import common_budget, frontier, mixture, test
from study_config import BASES

RISK = (0.0, 0.001, 0.005, 0.01, 0.025, 0.05, 0.10, 1.0)


def uniform_floor(times, base, bonus, percent):
    floor = (percent * base + 99) // 100
    prices = np.maximum(np.sort(times[times <= 2 * base]) - floor, 0)
    return int(np.count_nonzero(prices.cumsum() <= bonus + len(times) * (base - floor)))


def stream(name, pilot):
    meta = pd.read_csv(DATA / (name + ".csv"))
    stem = "recourse_comparison" if pilot else "recourse_" + name
    archive = read(stem).query('volume == @name and target == @QUOTA and method == "primary"')
    for rep in range(1 if pilot else 12):
        arrivals = [first_discoveries(row, rep) for row in meta.itertuples()]
        hits = np.array([a[QUOTA - 1] if len(a) >= QUOTA else 1500001 for a in arrivals])
        for base in BASES:
            ref = archive[(archive.base == base) & (archive.rep == rep)]
            assert len(ref) == 6 and ref.reference.eq((hits <= base).sum()).all()
            for free in (False, True):
                bonus = ((4 if free else 1) * FEE_US) // FLAT
                risk, count = frontier(hits, base, QUOTA, bonus)
                floors = {
                    f"floor_{p}": uniform_floor(hits, base, bonus, p) for p in (100, 99, 95, 90, 0)
                }
                assert floors["floor_100"] == count[risk == 0].max()
                assert floors["floor_0"] == count[-1] and ref.best.le(count[-1]).all()
                if not free:
                    assert ref.once.eq(floors["floor_100"]).all()
                assert (np.diff(risk) >= -1.0e-12).all()
                record = dict(
                    volume=name,
                    rep=rep,
                    base=base,
                    free_launches=free,
                    reference=ref.reference.mean(),
                    once=ref.once.mean(),
                    filled=ref.filled.mean(),
                    best=ref.best.mean(),
                    **floors,
                )
                yield record, (risk, count)


def main(pilot):
    verify()
    checks = test(pilot)
    print("exhaustive comparisons", len(checks), "maximum error", checks.error.max(), flush=True)
    names = DEVELOPMENT if pilot else NEW
    cases = [entry for name in names for entry in stream(name, pilot)]
    rows, summary = [], []
    for base in BASES:
        for free in (False, True):
            parts = [
                (r, curve) for r, curve in cases if r["base"] == base and r["free_launches"] == free
            ]
            assert len(parts) == len(names) * (1 if pilot else 12)
            goal = sum(r["filled"] for r, _ in parts)
            curves = [curve for _, curve in parts]
            minimum = (
                0.0
                if goal <= sum(r["floor_100"] for r, _ in parts)
                else common_budget(curves, goal)
            )
            for delta in RISK:
                values = np.array([mixture(risk, count, delta) for risk, count in curves])
                assert (values.sum() >= goal - 1.0e-7) == (delta >= minimum - 1.0e-9)
                rows.extend(
                    dict(**record, delta=delta, randomized_upper=v)
                    for (record, _), v in zip(parts, values)
                )
                pooled = {
                    k: np.mean([r[k] for r, _ in parts]) * len(names)
                    for k in parts[0][0]
                    if k not in ("volume", "rep", "base", "free_launches")
                }
                summary.append(
                    dict(
                        base=base,
                        free_launches=free,
                        delta=delta,
                        **pooled,
                        randomized_upper=values.mean() * len(names),
                        min_risk=minimum,
                    )
                )
    result = pd.DataFrame(summary)
    print(result.query("delta in [0.01, 0.05]").round(5).to_string(index=False))
    if pilot:
        return
    df = pd.DataFrame(rows)
    assert (
        len(df) == 1152
        and not df.duplicated(["volume", "rep", "base", "free_launches", "delta"]).any()
    )
    frozen = (
        read("recourse_summary").query('target == @QUOTA and method == "primary"').set_index("base")
    )
    for base, block in result.groupby("base"):
        for key in ("reference", "filled", "once", "best"):
            np.testing.assert_allclose(block[key], frozen.at[base, key])
    save(df, "quota_relaxed_once_paths")
    save(result, "quota_relaxed_once_summary")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["pilot", "full"])
    main(cli.parse_args().stage == "pilot")
