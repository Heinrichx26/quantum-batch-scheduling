"""Extra submission delay that exhausts the mean time saved over fixed service.

Use metered decisions as recorded. A uniform extra wait costs w per extra
job. Summaries are sums of the three stream means, with one control allowance
per batch. A negative root means a slowdown even with zero incremental wait.
"""

import argparse

import numpy as np
import pandas as pd

from publication_data import save
from quota_audit import read
from quota_duration import FEE_US, FLAT
from quota_recourse_audit import elapsed
from quota_recourse_test import NEW
from quota_turnaround import PLANNING
from study_config import ORDER

KEYS = ["volume", "rep", "arrival", "base", "method"]


def paths(pilot):
    batches = read("live_batches")
    if pilot:
        batches = batches[batches.rep == 0]
    assert not batches.duplicated(KEYS + ["step"]).any()
    batches["fixed_s"] = (batches.n * batches.base * FLAT + FEE_US) / 1.0e6
    batches["control_s"] = PLANNING
    batches["excess"] = batches.jobs - 1
    columns = ["filled", "spent", "jobs", "fixed_s", "control_s", "cpu_ms", "excess"]
    grouped = batches.groupby(KEYS)
    assert grouped.size().eq(3).all()
    trials = grouped[columns].sum().reset_index()
    trials["cap"] = trials.fixed_s + FEE_US / 1.0e6
    assert trials.spent.le(trials.cap + 1.0e-8).all()
    reference = read("wall_paths").query('method == "primary"')
    trials = trials.merge(
        reference[KEYS[:-1] + ["reference", "best"]],
        on=KEYS[:-1],
        how="left",
        validate="many_to_one",
    )
    assert trials.filled.between(trials.reference, trials.best).all()
    expected = len(ORDER) * (1 if pilot else 12)
    assert trials.groupby(["base", "method", "volume"]).size().eq(expected).all()
    return trials


def evaluate(trials):
    rows = []
    for method, block in trials.groupby("method"):
        delays = elapsed(block)
        time_saved = delays.groupby(["base", "volume"]).saved_s.mean().groupby(level="base").sum()
        for base, g in block.groupby("base"):
            t = g.groupby("volume").mean(numeric_only=True).sum()
            assert g.volume.nunique() == len(NEW) and t.excess > 0
            net = g.fixed_s - g.spent - g.control_s
            intercept = t.fixed_s - t.spent - t.control_s
            root = intercept / t.excess
            residual = net - g.excess * root
            np.testing.assert_allclose(residual.mean(), 0.0, atol=1.0e-8)
            rows.append(
                dict(
                    base=base,
                    method=method,
                    paths=len(g),
                    filled=t.filled,
                    fixed_s=t.fixed_s,
                    spent=t.spent,
                    jobs=t.jobs,
                    extra_jobs=t.excess,
                    control_s=t.control_s,
                    savings_zero_wait_s=intercept,
                    break_even_s=root,
                    feasible_at_zero=bool(intercept >= 0),
                    warm_cpu_break_even_s=(t.fixed_s - t.spent - t.cpu_ms / 1000) / t.excess,
                    transfer_saved_s=time_saved[base],
                    equivalent_wait_s=(intercept - time_saved[base]) / t.excess,
                    fraction_faster_zero=(net > 1.0e-8).mean(),
                    fraction_faster_5s=(net - g.excess * 5 > 1.0e-8).mean(),
                )
            )
    return pd.DataFrame(rows).sort_values(["base", "method"])


def check(result):
    wall = read("wall_summary")
    updated = read("renewal_full_summary").query('method == "capped" and layout == "archive"')
    expected = pd.concat([wall, updated], ignore_index=True)
    keys = ["base", "method"]
    metrics = ["filled", "spent", "jobs"]
    pd.testing.assert_frame_equal(
        result.set_index(keys)[metrics].sort_index(),
        expected.set_index(keys)[metrics].sort_index(),
        atol=1.0e-7,
        rtol=0.0,
    )
    matched = result.merge(wall, on=keys, validate="one_to_one")
    assert len(matched) == len(wall)
    np.testing.assert_allclose(matched.transfer_saved_s, matched.saved_s, atol=1.0e-7, rtol=0.0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=["pilot", "full"])
    pilot = cli.parse_args().stage == "pilot"
    result = evaluate(paths(pilot))
    print(result.round(5).to_string(index=False))
    if not pilot:
        check(result)
        save(result, "quota_break_even")
