from functools import lru_cache

import numpy as np
import pandas as pd

from quota_audit import read
from quota_budget import curves
from quota_distinct import DATA, QUOTA
from quota_duration import FEE_US
from quota_reserve import TICK, evidence
from quota_trigger import optimize
from study_config import COHORTS

COHORT_LIST = COHORTS[1:] + ("timing",)


@lru_cache(None)
def training():
    meta = pd.read_csv(DATA / "sample.csv").query('split=="test"')
    history = read("economy_sample_lanes")
    g = history[history.method.eq("fixed") & history.base.eq(750000)]
    events = g.pivot(index="molecule", columns="rep", values="trigger").loc[meta.molecule]
    assert events.shape == (28, 12) and not events.isna().any().any()
    return meta[["ne", "no"]].to_numpy(), (events.to_numpy() + TICK - 1) // TICK


@lru_cache(None)
def laws(source):
    meta = pd.read_csv(DATA / (source + ".csv"))
    if source == "sample":
        meta = meta[meta.split.eq("test")]
    train, events = training()
    m = len(train)
    distance = ((meta[["ne", "no"]].to_numpy()[:, None, :] - train[None, :, :]) ** 2).sum(2)
    if source == "sample":
        np.fill_diagonal(distance, 1 << 30)
    order = np.argsort(distance, axis=1, kind="stable")[:, : int(np.ceil(np.sqrt(m)))]
    return events[order].reshape(len(meta), -1)


@lru_cache(None)
def starts(source, base, lower):
    marginal = laws(source)
    charge = (FEE_US + lower * TICK - 1) // (lower * TICK)
    output = {}
    for law in ["robust", "independent", "single"]:
        a, d, x, score = optimize(marginal, base // TICK, base // (10 * TICK), charge, law)
        output[law] = a, d * TICK, x * TICK, score * TICK
    assert output["independent"][3] >= output["robust"][3] >= output["single"][3]
    output["half"] = -1, np.full(len(marginal), base // 2), None, 0.0
    output["screened"] = screened_plan(marginal, base, charge)
    return output


def screened_plan(marginal, base, charge):
    # Allow the empirical mass of one neighbour to miss the trigger.
    neighbours = int(np.ceil(np.sqrt(len(training()[0]))))
    protected = optimize(
        marginal, base // TICK, base // (10 * TICK), charge, reliability=1 - 1 / neighbours
    )
    if protected is None:
        return -1, np.full(len(marginal), base // 2), None, 0.0
    a, d, x, score = protected
    return a, d * TICK, x * TICK, score * TICK


def checkpoint(series, base, lower, plan, refresh):
    trigger, d, x, _ = plan
    seen, a, b = evidence(series, d)
    active = seen < QUOTA
    free = int((base - d[~active]).sum())
    enabled = free * lower >= FEE_US if refresh else trigger >= 0 and not active[trigger]
    if not active.any() or not enabled:
        return d, 1, seen, a, b
    assert free * lower >= FEE_US
    used = d.copy()
    if refresh:
        width = base - d[active]
        success = curves(a[active], b[active], QUOTA - seen[active], width)[:, ::TICK]
        grid = np.arange(success.shape[1]) * TICK
        reward = success * (width[:, None] - grid)
        extra = reward.argmax(1) * TICK
        used[active] += np.where(extra > 0, extra, width)
    else:
        used[active] = x[active]
    if np.array_equal(used, d):
        return used, 1, seen, a, b
    assert (used >= d).all() and (used <= base).all()
    return used, 2, *evidence(series, used)
