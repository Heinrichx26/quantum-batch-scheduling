"""Exploratory follow-up to the frozen multi-target comparison, not a new split.

Apply the alternative only where the original sparse-support predicate fires.
First exercise the planning calculation on historical and development data.
Retain the sealed outcomes as paired controls on every stream.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import numpy as np
import pandas as pd

from publication_data import save
from quota_audit import read
from quota_credit_value import settlement
from quota_distinct import DATA
from quota_duration import FEE_US, FLAT
from quota_recourse import forecast
from quota_recourse_test import DEVELOPMENT, KEY, NEW, verify
from quota_scarce import sparse
from quota_sparse_dispatch import action
from quota_stream import dataset
from quota_threshold import execute
from study_config import BASES, ORDER


def check(max_count):
    rng = np.random.default_rng(25571)
    for _ in range(max_count):
        n, width, limit = rng.integers([1, 2, 1], [5, 8, 18])
        f = np.sort(rng.random((n, width)), axis=1)
        future = np.sort(rng.random(limit + 1))[::-1]
        carry = future[0] + rng.random() * 0.1
        tol = 0.05 / n
        plan, score, value = settlement(f, future, carry, tol)
        orders = np.array(list(product(range(width), repeat=n)))
        orders = orders[orders.sum(1) <= limit]
        totals = orders.sum(1)
        gains = (f[np.arange(n), orders] - f[:, 0]).sum(1) + future[totals]
        gains[totals == 0] = carry
        assert abs(gains.max() - score) < 1.0e-9
        assert plan.sum() == totals[gains >= score - tol].min()
        assert abs(gains[(orders == plan).all(1)].item() - value) < 1.0e-9


def run(task):
    name, rep = task
    meta = pd.read_csv(DATA / (name + ".csv"))
    samples, _, widths = dataset(name, BASES[0], rep)
    groups = np.array_split(np.arange(len(samples)), 3)
    rows, checked = [], set()
    for target in (4000, 8000):
        law = forecast(meta[["ne", "no"]].to_numpy(), target)
        hits = np.array(
            [s.first[target - 1] if len(s.first) >= target else 1500001 for s in samples]
        )
        for base in BASES:
            if not sparse(base, target):
                continue
            cap = len(meta) * base * FLAT + 4 * FEE_US
            acts, prices = [], []
            for ids in groups:
                h = hits[ids]
                prices.append(np.sort(h[(h > base) & (h <= 2 * base)] - base) * FLAT)
                acts.append(
                    action(
                        [samples[i] for i in ids],
                        widths[ids],
                        base,
                        target,
                        law.subset(ids),
                        h,
                        checked,
                    )
                )
            for method in ("reserve", "value"):
                result = execute(ORDER, acts, prices, method, cap, known_horizon=True)
                assert result["spent"].max() <= cap / 1.0e6
                for j, seq in enumerate(ORDER):
                    rows.append(
                        dict(
                            volume=name,
                            rep=rep,
                            arrival="-".join(map(str, seq)),
                            base=base,
                            target=target,
                            method=method,
                            filled=result["filled"][j],
                            spent=result["spent"][j],
                            jobs=result["jobs"][j],
                            blocked=int(result["skipped"][j] > 0),
                        )
                    )
    lookup = {s.molecule: s for s in samples}
    checks = []
    for mol, base, target, amount in sorted(checked):
        sample = lookup[mol]
        got = sample.validate(amount, 8670 + rep, target)
        before = len(sample.delivered(base, target))
        assert got >= before and (got == target or amount >= base)
        checks.append(
            dict(
                volume=name,
                rep=rep,
                base=base,
                target=target,
                molecule=mol,
                work=amount,
                before=before,
                delivered=got,
            )
        )
    return rows, checks


def main(stage):
    pilot = stage == "pilot"
    verify()
    check(10 if pilot else 512)
    old = read("recourse_comparison")
    names = DEVELOPMENT if stage != "full" else DEVELOPMENT + NEW
    if pilot:
        results = [run((v, 0)) for v in names]
    else:
        with ProcessPoolExecutor(3) as pool:
            results = list(pool.map(run, [(v, r) for v in names for r in range(12)]))
    data, checks = [pd.DataFrame([row for item in results for row in item[i]]) for i in (0, 1)]
    if stage == "full":
        old = pd.concat([old] + [read("recourse_" + v) for v in NEW])
    original = old.query('method=="primary"')[
        KEY + ["reference", "once", "best", "filled", "spent", "blocked"]
    ]
    original = original.rename(
        columns={"filled": "primary", "spent": "primary_s", "blocked": "primary_blocked"}
    )
    pairs = data.merge(original, on=KEY, validate="many_to_one")
    assert len(pairs) == len(data) and not pairs.duplicated(KEY + ["method"]).any()
    assert pairs.filled.between(pairs.reference, pairs.best).all()
    pairs["win"] = pairs.filled > pairs.primary
    pairs["loss"] = pairs.filled < pairs.primary
    by = ["volume", "base", "target", "method"]
    table = pairs.groupby(by, as_index=False).mean(numeric_only=True).drop(columns="rep")
    print(
        table[
            [
                "volume",
                "base",
                "target",
                "method",
                "reference",
                "once",
                "primary",
                "filled",
                "best",
                "blocked",
                "win",
                "loss",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    if not pilot:
        stem = "quota_sparse_" + stage
        save(pairs, stem + "_paths")
        save(checks, stem + "_checks")
        save(table, stem + "_summary")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["pilot", "development", "full"])
    main(cli.parse_args().stage)
