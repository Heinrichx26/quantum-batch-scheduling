"""Chemical-class transfer after policy development on the existing archive.

One stream per class. Remove the entire class from the forecast bank before
constructing any predictor or opening. All methods use the same remaining
records. This is a stress test of historical support, including development
records. The original independent evaluation uses the three sealed volumes.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import numpy as np
import pandas as pd

from publication_data import save
from quota_audit import read
from quota_distinct import DATA, QUOTA, Sequence
from quota_duration import FEE_US, FLAT
from quota_molecules import first_discoveries
from quota_nominal import solve
from quota_nominal_replay import operation
from quota_oacp_test import build
from quota_pooled_opening import opening
from quota_pooled_test import fallback
from quota_recourse import action_for, forecast, records
from quota_recourse_test import DEVELOPMENT, NEW, verify
from quota_reserve import TICK
from quota_rollup import forward
from quota_scarce import Law, history_meta
from quota_threshold import execute
from study_config import BASES, ORDER


@lru_cache(None)
def catalogue():
    labels = pd.read_csv(DATA.parent / "molecules_info.csv").set_index("ID")["Molecule class"]
    parts = [history_meta()] + [pd.read_csv(DATA / (name + ".csv")) for name in DEVELOPMENT + NEW]
    table = pd.concat(parts, ignore_index=True)
    table["category"] = table.molecule.map(labels)
    assert table.molecule.is_unique and len(table) == 398
    assert table.category.notna().all() and table.category.nunique() == 16
    return table


def neighbours(features, rows):
    train, hits = records(QUOTA)
    distance = np.linalg.norm(features[:, None, :] - train[rows][None, :, :], axis=2)
    ix = np.argsort(distance, axis=1, kind="stable")[:, :6]
    times = hits[rows][ix].reshape(len(features), -1)
    weights = 1.0 / (1.0 + np.take_along_axis(distance, ix, axis=1))
    weights = np.repeat(weights, hits.shape[1], axis=1)
    weights /= weights.sum(axis=1, keepdims=True)
    order = np.argsort(times, axis=1, kind="stable")
    return Law(
        np.take_along_axis((times + TICK - 1) // TICK * TICK, order, axis=1),
        np.take_along_axis(weights, order, axis=1),
    )


def prepare(category):
    meta = catalogue()
    bank = meta.iloc[:245]
    group = meta[meta.category == category]
    eligible = bank.category.to_numpy() != category
    assert set(bank.molecule[eligible]).isdisjoint(group.molecule)
    features = group[["ne", "no"]].to_numpy()
    complete = neighbours(features, np.ones(245, dtype=bool))
    original = forecast(features, QUOTA)
    np.testing.assert_array_equal(complete.times, original.times)
    np.testing.assert_array_equal(complete.weights, original.weights)
    law = neighbours(features, eligible)
    blocks = np.array_split(np.arange(len(group)), 3)
    plans, audits = {}, []
    for base in BASES:
        for j, ids in enumerate(blocks):
            batch = law.subset(ids)
            alternatives = solve(batch, base, 87630 + int(group.molecule.iloc[0]) * 10 + base + j)
            exact = next(record for record in alternatives if record["method"] == "CABS")
            assert exact["loss_s"] < 1.0e-7
            extra = opening(batch, base)
            plans[base, j] = (batch, exact, extra)
            audits.append(
                dict(
                    category=category,
                    base=base,
                    batch=j,
                    size=len(ids),
                    training=int(eligible.sum()),
                    eligible=extra is not None,
                    loss_s=exact["loss_s"],
                    options=exact["options"],
                )
            )
    return group, blocks, plans, audits


def priced(actions, cap, base, parameters):
    unit = base * FLAT
    values = []
    for order in ORDER:
        balance, done, jobs = FEE_US, 0, 0
        price = parameters.initial / unit
        for pos, i in enumerate(order):
            gain, balance, calls, price, _ = actions[i](
                balance, 2 - pos, "repair", price, parameters.eta / unit**2
            )
            done += gain
            jobs += calls
        values.append((done, (cap - balance) / 1.0e6, jobs))
    return values


def evaluate(samples, hits, widths, blocks, plans, base, params, checked):
    cap = len(samples) * base * FLAT + 4 * FEE_US
    baseline = int((hits <= base).sum())
    prices, releases, exact, primary, pooled, greedy, rates = [], [], [], [], [], [], []
    for j, ids in enumerate(blocks):
        block = [samples[i] for i in ids]
        h = hits[ids]
        prices.append(np.sort(h[(h > base) & (h <= 2 * base)] - base) * FLAT)
        releases.append(int(np.maximum(0, base - h).sum()) * FLAT)
        law, nominal, alternative = plans[base, j]
        fixed = action_for(block, widths[ids], base, QUOTA, law, h, checked, "primary")
        primary.append(fixed)
        greedy.append(action_for(block, widths[ids], base, QUOTA, law, h, checked, "greedy"))
        exact.append(operation(block, widths[ids], base, nominal, h, checked))
        rates.append(build(block, widths[ids], base, law, h, checked))
        if alternative is None:
            pooled.append(fixed)
        else:
            other = operation(block, widths[ids], base, alternative, h, checked)
            pooled.append(fallback(fixed, other))
    upper = baseline + forward(ORDER, [np.r_[0, p.cumsum()] for p in prices], releases, FEE_US)
    once = baseline + np.count_nonzero(np.sort(np.concatenate(prices)).cumsum() <= FEE_US)
    results = {"repair": priced(rates, cap, base, params)}
    tests = [
        ("primary", primary),
        ("pooled", pooled),
        ("greedy", greedy),
        ("current", exact),
        ("reserve", exact),
    ]
    for label, acts in tests:
        run = execute(ORDER, acts, prices, label, cap, known_horizon=True)
        assert np.all(run["improved"] <= upper)
        results[label] = list(zip(run["filled"], run["spent"], run["jobs"]))
    for method, paths in results.items():
        for j, (filled, spent, jobs) in enumerate(paths):
            assert baseline <= filled <= upper[j] and spent <= cap / 1.0e6 and 3 <= jobs <= 9
            yield dict(
                base=base,
                method=method,
                arrival="-".join(map(str, ORDER[j])),
                reference=baseline,
                once=once,
                best=upper[j],
                filled=filled,
                spent=spent,
                jobs=jobs,
                fixed_s=(cap - FEE_US) / 1.0e6,
            )


def trial(task):
    category, pilot = task
    group, blocks, plans, audits = prepare(category)
    params = read("oacp_parameters").query('method == "repair"').set_index("base")
    widths = group.no.to_numpy() * 2
    rows, checks = [], []
    for rep in range(1 if pilot else 12):
        samples = [Sequence(i, 156881 + 100 * i + rep) for i in group.molecule]
        for sample, row in zip(samples, group.itertuples()):
            np.testing.assert_array_equal(sample.first, first_discoveries(row, rep))
        hits = np.array([s.first[QUOTA - 1] if len(s.first) >= QUOTA else 1500001 for s in samples])
        checked = {(sample.molecule, base, QUOTA, base) for sample in samples for base in BASES}
        for base in BASES:
            cases = evaluate(samples, hits, widths, blocks, plans, base, params.loc[base], checked)
            rows.extend(dict(category=category, n=len(group), rep=rep, **row) for row in cases)
        lookup = {s.molecule: s for s in samples}
        for molecule, base, work in sorted({(key[0], key[1], key[-1]) for key in checked}):
            sample = lookup[molecule]
            got = sample.validate(work, 8670 + rep, QUOTA)
            assert got >= len(sample.delivered(base)) and (work >= base or got == QUOTA)
            checks.append(dict(molecule=molecule, rep=rep, base=base, work=work, delivered=got))
    print(category, len(group), len(checks), flush=True)
    return rows, checks, audits


def main(pilot):
    verify()
    sizes = catalogue().category.value_counts()
    if pilot:
        results = [trial((category, True)) for category in (sizes.index[0], sizes.index[-1])]
    else:
        with ProcessPoolExecutor(3) as pool:
            results = list(pool.map(trial, [(category, False) for category in sizes.index]))
    df, checks, audit = [pd.DataFrame([r for p in results for r in p[i]]) for i in range(3)]
    keys = ["base", "category", "method"]
    assert not df.duplicated(keys + ["rep", "arrival"]).any()
    metrics = ["reference", "once", "best", "filled", "fixed_s", "spent", "jobs"]
    groups = df.groupby(keys)[["n"] + metrics].mean()
    summary = groups.groupby(["base", "method"]).sum()
    summary["growth_pct"] = (summary.filled / summary.reference - 1) * 100
    summary["saving_pct"] = (1 - summary.spent / summary.fixed_s) * 100
    summary["gain_groups"] = (groups.filled > groups.reference).groupby(["base", "method"]).sum()
    summary["tight_groups"] = (groups.best == groups.reference).groupby(["base", "method"]).sum()
    print(summary.round(4).to_string(), flush=True)
    if not pilot:
        assert len(df) == 13824 and len(audit) == 96 and summary.n.eq(398).all()
        save(audit, "quota_class_openings")
        save(checks, "quota_class_checks")
        save(df, "quota_class_paths")
        save(groups.reset_index(), "quota_class_groups")
        save(summary.reset_index(), "quota_class_summary")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["pilot", "full"])
    main(cli.parse_args().stage == "pilot")
