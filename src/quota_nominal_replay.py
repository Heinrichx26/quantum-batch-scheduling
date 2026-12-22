"""Use the same historical laws, paid signals, horizon and settlement budget.

CABS and the ISA exchange kernel optimize nominal expected recovery before
a paid top-up. Apply each selected opening for all arrivals and replicates.
Use the sealed post-observation optimizer, including its remaining-horizon
reserve. The alternative spends on the current batch without that reserve.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import copy
from functools import lru_cache

import numpy as np
import pandas as pd

from publication_data import save
from quota_audit import read
from quota_carry import controller
from quota_distinct import DATA, QUOTA
from quota_duration import FEE_US, FLAT
from quota_nominal import solve
from quota_recourse import adjust_tolerance, forecast, observe
from quota_recourse_test import NEW, verify
from quota_reserve import TICK
from quota_stream import dataset
from quota_threshold import execute
from study_config import BASES, ORDER


def operation(series, widths, base, record, hits, checked):
    first = record["first"]
    fixed = int((hits <= base).sum())

    @lru_cache(None)
    def observation():
        return observe(series, base, first, QUOTA, True)

    @lru_cache(None)
    def prepare(periods):
        state = copy(observation())
        adjust_tolerance(state, periods)
        return state, controller(state)

    def act(balance, mode, last, remaining):
        reserve = remaining * FEE_US if mode == "reserve" else 0
        if balance < FEE_US or (record["net_s"] <= 1.0e-9 and balance <= reserve + FEE_US):
            return fixed, 0, 1
        state, (dispatch, finish) = prepare(remaining + 1)
        units, economical = dispatch(balance, "economy", last, reserve=reserve)
        work, jobs, change = finish(units, economical)
        if units and not last:
            curves = state.predictions
            index = (work[state.active] - base) // TICK
            if (curves[np.arange(len(index)), index] - curves[:, 0]).sum() <= 0.05:
                work, jobs, change = finish(0, True)
        assert balance + change >= 0 and (work <= 2 * base).all()
        assert ((work >= base) | (work >= hits)).all()
        assert (work.sum() - base * len(work)) * FLAT + (jobs - 1) * FEE_US + change == 0
        waves = [first, state.paid - first, work - state.paid]
        assert sum(np.any(v) for v in waves) == jobs
        for w in waves:
            assert w.min() >= 0 and w.sum() < 10_000_000 and w @ widths <= 4_700_000_000
        for sample, amount in zip(series, work):
            key = (sample.molecule, base, int(amount))
            if key not in checked:
                prefix = sample.delivered(base)
                assert np.array_equal(prefix, sample.delivered(amount)[: len(prefix)])
                checked.add(key)
        return int((work >= hits).sum()), int(change), jobs

    return act


def plan(name, pilot):
    meta = pd.read_csv(DATA / (name + ".csv"))
    laws = forecast(meta[["ne", "no"]].to_numpy(), QUOTA)
    openings, trace = {}, []
    for base in BASES:
        for i, ids in enumerate(np.array_split(np.arange(len(meta)), 3)):
            seed = 38000 + 10 * NEW.index(name) + i + base
            for record in solve(laws.subset(ids), base, seed):
                openings[base, i, record["method"]] = record
                values = {k: v for k, v in record.items() if k != "first"}
                trace.append(
                    dict(
                        volume=name,
                        base=base,
                        batch=i,
                        **values,
                        first="-".join(map(str, record["first"])),
                    )
                )
    return trace, [(name, rep, openings) for rep in range(1 if pilot else 12)]


def run(task):
    name, rep, plans = task
    rows, checks = [], []
    original = read("recourse_" + name).query("target==@QUOTA and rep==@rep")
    for base in BASES:
        samples, hits, widths = dataset(name, base, rep)
        groups = np.array_split(np.arange(len(samples)), 3)
        cap = len(samples) * base * FLAT + 4 * FEE_US
        paid = original.query("base==@base")
        reference = paid.query('method=="primary"').set_index("arrival")
        oracle = paid[paid.method.str.startswith("arm")].groupby("arrival").filled.max()
        prices, checked = [], set()
        for ids in groups:
            h = hits[ids]
            prices.append(np.sort(h[(h > base) & (h <= 2 * base)] - base) * FLAT)
        for solver in ["CABS", "ISA"]:
            acts = [
                operation(
                    [samples[j] for j in ids],
                    widths[ids],
                    base,
                    plans[base, i, solver],
                    hits[ids],
                    checked,
                )
                for i, ids in enumerate(groups)
            ]
            for mode in ("current", "reserve"):
                result = execute(ORDER, acts, prices, mode, cap, known_horizon=True)
                for i, seq in enumerate(ORDER):
                    label = "-".join(map(str, seq))
                    rec = reference.loc[label]
                    filled = result["filled"][i]
                    assert rec.reference <= filled <= result["improved"][i] <= rec.best
                    assert result["spent"][i] <= cap / 1.0e6
                    rows.append(
                        dict(
                            volume=name,
                            rep=rep,
                            arrival=label,
                            base=base,
                            method=solver,
                            mode=mode,
                            filled=filled,
                            primary=rec.filled,
                            reference=rec.reference,
                            best=rec.best,
                            best_menu=oracle.loc[label],
                            spent=result["spent"][i],
                            primary_s=rec.spent,
                            blocked=int(result["skipped"][i] > 0),
                            win=int(rec.filled > filled),
                            loss=int(rec.filled < filled),
                        )
                    )
        lookup = {s.molecule: s for s in samples}
        for key, _, amount in sorted(checked):
            sample = lookup[key]
            got = sample.validate(amount, 8670 + rep, QUOTA)
            assert got >= len(sample.delivered(base)) and (got == QUOTA or amount >= base)
            checks.append(
                dict(volume=name, rep=rep, base=base, molecule=key, work=amount, delivered=got)
            )
    return rows, checks


def main(pilot):
    verify()
    names = NEW[:1] if pilot else NEW
    steps = [plan(v, pilot) for v in names]
    decisions = pd.DataFrame([d for records, _ in steps for d in records])
    tasks = [job for _, jobs in steps for job in jobs]
    print(decisions.groupby("method").loss_s.agg(["count", "max"]), flush=True)
    if pilot:
        output = [run(tasks[0])]
    else:
        with ProcessPoolExecutor(3) as pool:
            output = list(pool.map(run, tasks))
    df, checked = [pd.DataFrame([row for part in output for row in part[i]]) for i in (0, 1)]
    by = ["base", "method", "mode"]
    assert not df.duplicated(by + ["volume", "rep", "arrival"]).any()
    summary = df.groupby(by)[
        ["reference", "filled", "best_menu", "primary", "best", "spent", "primary_s"]
    ].mean() * len(names)
    summary[["win", "loss", "blocked"]] = df.groupby(by)[["win", "loss", "blocked"]].mean()
    print(summary.round(4).to_string(), flush=True)
    print("checks", len(checked), flush=True)
    if not pilot:
        assert len(df) == 1728 and len(decisions) == 36
        save(df, "quota_nominal_paths")
        save(decisions, "quota_nominal_openings")
        save(checked, "quota_nominal_checks")
        save(summary.reset_index(), "quota_nominal_summary")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["pilot", "full"])
    main(cli.parse_args().stage == "pilot")
