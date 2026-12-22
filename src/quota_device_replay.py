"""Apply the sealed decision rule to ibm_fez without fitting on its returns.

The Fez settings are three arrivals. Give all logical waves the same
prices as in the Aachen comparison. Keep one circuit with a missing
mapping in the paid volume, but give it no credit for valid outcomes.
The second partition excludes all molecules seen in the training bank.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from publication_data import save
from quota_credit import path_limits
from quota_distinct import DATA, QUOTA
from quota_duration import FEE_US, FLAT
from quota_fez_transfer import FezRequest
from quota_recourse import action_for, forecast
from quota_recourse_test import verify
from quota_rollup import forward
from quota_scarce import history_meta
from quota_threshold import execute
from study_config import BASES, ORDER, OUT


def request(row, rep, unmapped):
    sample = FezRequest(row, rep)
    if row.molecule == 575 and row.groups == 17:
        # Use the circuit index in the original time/randomization ordering.
        rng = np.random.default_rng([39000, row.molecule, row.groups, rep])
        pos = rng.permutation(row.circuits)[unmapped]
        keep = (sample.shots - 1) % row.circuits != pos
        assert (~keep).sum() == 2
        sample.shots, sample.ids = sample.shots[keep], sample.ids[keep]
        initial = np.sort(np.unique(sample.ids, return_index=True)[1])
        sample.first, sample.order = sample.shots[initial], sample.ids[initial]
    return sample


def trial(rep):
    info = pd.read_csv(DATA.parent / "postselection.csv")
    keys = info.query("molecule==575 and groups==17").sort_values(["time", "rep"])
    unmapped = np.flatnonzero((keys.time == 4) & (keys.rep == 599)).item()
    with np.load(OUT / "575_17.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["amounts"], keys.balanced.to_numpy())
    space = info[["molecule", "electrons", "orbitals"]].drop_duplicates()
    meta = pd.read_csv(OUT / "requests.csv").merge(space, validate="many_to_one")
    assert (meta.width == 2 * meta.orbitals).all() and meta.shots.sum() == 45_000_000
    samples = [request(r, rep, unmapped) for r in meta.itertuples()]
    incoming = forecast(meta[["electrons", "orbitals"]].to_numpy(), QUOTA)
    novel = ~meta.molecule.isin(history_meta().molecule)
    assert novel.sum() == 15
    rows, audit = [], []
    for subset, part in [("all", meta), ("new_ids", meta[novel])]:
        for base in BASES:
            actions, prices, released = [], [], []
            fixed = 0
            for setting, batch in part.groupby("groups"):
                ids = batch.index.to_numpy()
                block = [samples[i] for i in ids]
                hit = np.array(
                    [s.first[QUOTA - 1] if len(s.first) >= QUOTA else 1500001 for s in block]
                )
                fixed += int((hit <= base).sum())
                prices.append(np.sort(hit[(hit > base) & (hit <= 2 * base)] - base) * FLAT)
                released.append(int(np.maximum(0, base - hit).sum()) * FLAT)
                checked = {(s.molecule, base, QUOTA, base) for s in block}
                act = action_for(
                    block,
                    batch.width.to_numpy(),
                    base,
                    QUOTA,
                    incoming.subset(ids),
                    hit,
                    checked,
                    "primary",
                )
                actions.append((act, checked, setting, {s.molecule: s for s in block}))
            cap = len(part) * base * FLAT + 4 * FEE_US
            once = fixed + (np.sort(np.concatenate(prices)).cumsum() <= FEE_US).sum()
            cost = [np.r_[0, p.cumsum()] for p in prices]
            best = fixed + forward(ORDER, cost, released, FEE_US)
            widths = np.array(list(map(len, prices)), np.int64)
            grid = np.zeros((3, 1 + widths.max()), np.int64)
            for i, c in enumerate(cost):
                grid[i, : len(c)] = c
            result = execute(
                ORDER, [a[0] for a in actions], prices, "primary", cap, known_horizon=True
            )
            for j, seq in enumerate(ORDER):
                upper, _ = path_limits(seq, grid, widths, np.array(released), FEE_US, FEE_US)
                assert best[j] == fixed + upper >= result["filled"][j] >= fixed
                assert result["spent"][j] <= cap / 1.0e6
                rows.append(
                    dict(
                        subset=subset,
                        n=len(part),
                        base=base,
                        rep=rep,
                        arrival="-".join(map(str, seq)),
                        reference=fixed,
                        once=once,
                        best=best[j],
                        filled=result["filled"][j],
                        fixed_s=(cap - FEE_US) / 1.0e6,
                        cap_s=cap / 1.0e6,
                        spent=result["spent"][j],
                        waves=result["jobs"][j],
                        blocked=int(result["skipped"][j] > 0),
                    )
                )
            for _, checked, setting, lookup in actions:
                for mol, _, target, work in sorted(checked):
                    s = lookup[mol]
                    old = s.delivered(base)
                    got = s.validate(work, 72102 + rep, target)
                    assert np.array_equal(old, s.delivered(work)[: len(old)])
                    assert got >= len(old) and (work >= base or got == target) and work <= 2 * base
                    audit.append(
                        dict(
                            subset=subset,
                            rep=rep,
                            groups=setting,
                            molecule=mol,
                            base=base,
                            work=work,
                            before=len(old),
                            delivered=got,
                        )
                    )
    print("checked", rep, len(audit), flush=True)
    return rows, audit


def main(pilot):
    verify()
    if pilot:
        results = [trial(0)]
    else:
        with ProcessPoolExecutor(3) as pool:
            results = list(pool.map(trial, range(12)))
    df, audit = [pd.DataFrame([r for item in results for r in item[i]]) for i in (0, 1)]
    by = ["subset", "n", "base"]
    summary = df.groupby(by, as_index=False).mean(numeric_only=True).drop(columns="rep")
    summary["saving_pct"] = 100 * (1 - summary.spent / summary.fixed_s)
    print(summary.round(4).to_string(index=False))
    if not pilot:
        assert len(df) == 288
        save(df, "quota_device_replay")
        save(audit, "quota_device_checks")
        save(summary, "quota_device_summary")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["pilot", "full"])
    main(cli.parse_args().stage == "pilot")
