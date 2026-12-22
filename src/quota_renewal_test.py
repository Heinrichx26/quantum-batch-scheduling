"""Paired use of the option value when the final spare fee is at stake.

Value-only chooses the robust optimum. Capped retains the guarded opening
if its expected release is within a setup fee of that of the optimum.
The latter keeps the original admission rule with the pooled fallback when
no single reliable request exists. Outside the low-balance state all methods
share the same code. This is a within-archive mechanism study.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from publication_data import save
from quota_audit import read
from quota_class_transfer import catalogue, neighbours
from quota_distinct import DATA, QUOTA, Sequence
from quota_duration import FEE_US, FLAT
from quota_molecules import first_discoveries
from quota_nominal_replay import operation
from quota_oacp_test import initial_offers
from quota_pooled_opening import opening
from quota_pooled_test import fallback, groups
from quota_recourse import action_for, forecast
from quota_recourse_test import DEVELOPMENT, NEW, verify
from quota_renewal_value import exhaust, renewal
from quota_rollup import forward
from quota_stream import dataset
from quota_threshold import execute
from study_config import BASES, ORDER


def decisions(block, widths, base, law, hits, checked):
    regular = action_for(block, widths, base, QUOTA, law, hits, checked, "primary")
    proposed = renewal(law, base)
    alternative = operation(block, widths, base, proposed, hits, checked)
    valued = fallback(regular, alternative)
    _, guarded, credible, net = initial_offers(law, base)
    capped = regular
    if credible and net >= FEE_US:

        def release(size):
            prob = (law.weights * (law.times <= size[:, None])).sum(axis=1)
            return ((base - size) * prob).sum() * FLAT

        if release(proposed["first"]) - release(guarded) > FEE_US:
            capped = valued
    elif not credible:
        joint = opening(law, base)
        if joint is not None:
            capped = fallback(regular, operation(block, widths, base, joint, hits, checked))
    return regular, valued, capped


def score(meta, series, blocks, law, base, checked):
    width = meta.no.to_numpy() * 2
    hits = np.array([s.first[QUOTA - 1] if len(s.first) >= QUOTA else 1500001 for s in series])
    ids = np.concatenate(blocks)
    baseline = int((hits[ids] <= base).sum())
    cap = len(ids) * base * FLAT + 4 * FEE_US
    plans, released, prices = [], [], []
    for idx in blocks:
        h = hits[idx]
        prices.append(np.sort(h[(h > base) & (h <= 2 * base)] - base) * FLAT)
        released.append(int(np.maximum(0, base - h).sum()) * FLAT)
        plans.append(
            decisions([series[i] for i in idx], width[idx], base, law.subset(idx), h, checked)
        )
    upper = baseline + forward(ORDER, [np.r_[0, p.cumsum()] for p in prices], released, FEE_US)
    for label, choices in zip(("primary", "value", "capped"), zip(*plans)):
        run = execute(ORDER, choices, prices, "primary", cap, known_horizon=True)
        assert (run["filled"] >= baseline).all() and (run["improved"] <= upper).all()
        assert (run["spent"] <= cap / 1.0e6).all()
        for j, seq in enumerate(ORDER):
            yield dict(
                base=base,
                arrival="-".join(map(str, seq)),
                method=label,
                reference=baseline,
                filled=run["filled"][j],
                best=upper[j],
                spent=run["spent"][j],
                jobs=run["jobs"][j],
                blocked=int(run["skipped"][j] > 0),
            )


def audit(samples, checked, rep):
    lookup = {s.molecule: s for s in samples}
    for mol, base, work in sorted({(key[0], key[1], key[-1]) for key in checked}):
        sample = lookup[mol]
        got = sample.validate(work, 8670 + rep, QUOTA)
        assert got >= len(sample.delivered(base)) and (work >= base or got == QUOTA)
        yield dict(rep=rep, molecule=mol, base=base, work=work, delivered=got)


def split_trial(params):
    development, rep = params
    names = DEVELOPMENT if development else NEW
    parts = [pd.read_csv(DATA / (name + ".csv")) for name in names]
    meta = pd.concat(parts, ignore_index=True)
    series = [s for name in names for s in dataset(name, BASES[0], rep)[0]]
    law = forecast(meta[["ne", "no"]].to_numpy(), QUOTA)
    rows, checked = [], set()
    bounds = np.cumsum([len(p) for p in parts])[:-1]
    for layout, ix in groups(meta, rep, development):
        for stream, part in enumerate(np.split(ix, bounds)):
            blocks = np.array_split(part, 3)
            for base in BASES:
                trial = score(meta, series, blocks, law, base, checked)
                rows.extend(dict(layout=layout, stream=str(stream), rep=rep, **r) for r in trial)
    return rows, list(audit(series, checked, rep))


def class_trial(category):
    meta = catalogue()
    group = meta[meta.category == category]
    rows, checks = [], []
    law = neighbours(group[["ne", "no"]].to_numpy(), meta.category.to_numpy()[:245] != category)
    blocks = np.array_split(np.arange(len(group)), 3)
    for rep in range(12):
        checked = set()
        samples = [Sequence(k, 156881 + 100 * k + rep) for k in group.molecule]
        for sample, row in zip(samples, group.itertuples()):
            np.testing.assert_array_equal(sample.first, first_discoveries(row, rep))
        for base in BASES:
            trial = score(group, samples, blocks, law, base, checked)
            rows.extend(dict(layout="class", stream=category, rep=rep, **r) for r in trial)
        checks.extend(audit(samples, checked, rep))
    return rows, checks


def main(stage):
    pilot = stage == "pilot"
    development = stage != "full"
    verify()
    proof = pd.DataFrame(exhaust(16 if pilot else 256))
    print("LPs", proof.programs.sum(), "error", proof.error.max(), flush=True)
    if pilot:
        results = [split_trial((True, 0))]
    else:
        with ProcessPoolExecutor(3) as pool:
            results = list(pool.map(split_trial, [(development, i) for i in range(12)]))
            if not development:
                results.extend(pool.map(class_trial, catalogue().category.unique()))
    data, checks = [pd.DataFrame([r for p in results for r in p[i]]) for i in (0, 1)]
    key = ["base", "layout", "stream", "rep", "arrival"]
    frozen = data[data.method == "primary"].set_index(key)
    if not pilot:
        stored = read("pooled_" + stage + "_paths").rename(
            columns={"primary": "original", "primary_s": "original_s"}
        )
        stored["stream"] = stored.stream.astype(str)
        if not development:
            prior = read("class_paths").query('method=="primary"').assign(layout="class")
            stored = pd.concat(
                [
                    stored,
                    prior.rename(
                        columns={"category": "stream", "filled": "original", "spent": "original_s"}
                    ),
                ],
                ignore_index=True,
            )
        reference = stored.set_index(key)[["original", "original_s"]].sort_index()
        np.testing.assert_allclose(
            frozen[["filled", "spent"]].sort_index(), reference, rtol=0, atol=1.0e-7
        )
        assert frozen.sort_index().index.equals(reference.index)
    ref = frozen.filled.rename("primary")
    table = data.join(ref, on=key, validate="many_to_one")
    table["win"] = table.filled > table.primary
    table["loss"] = table.filled < table.primary
    by = ["base", "layout", "method"]
    assert not table.duplicated(key + ["method"]).any()
    grouped = table.groupby(by)
    summary = (
        grouped[["reference", "best", "filled", "spent", "jobs"]]
        .mean()
        .mul(grouped.stream.nunique(), axis=0)
    )
    summary[["win", "loss"]] = grouped[["win", "loss"]].sum()
    print(summary.round(4).to_string(), flush=True)
    if not pilot:
        prefix = "quota_renewal_" + stage
        save(proof, prefix + "_proof")
        save(table, prefix + "_paths")
        save(checks, prefix + "_checks")
        save(summary.reset_index(), prefix + "_summary")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["pilot", "development", "full"])
    main(cli.parse_args().stage)
