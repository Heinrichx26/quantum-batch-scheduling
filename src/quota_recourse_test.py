"""Sequential service test. Independent volumes, three batches per volume.

Use all complete records of each volume in archival order, all 6 arrivals,
12 shuffles each. The primary quota is 2000, both the 100k and 250k grants.
All other target sizes are sensitivity checks. Selection is fixed at 2048
samples, 100 seeds, and the full eight-batch historical bank (245 requests).
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from publication_data import check_inputs, save
from quota_admission import admission_action, forecasts
from quota_audit import read
from quota_distinct import DATA, QUOTA
from quota_duration import FEE_US, FLAT
from quota_holdout_peers import option
from quota_ranking import select
from quota_recourse import TARGETS, action_for, adjust_tolerance, forecast, histories
from quota_rollup import forward
from quota_scarce import history_meta
from quota_stream import dataset
from quota_threshold import execute
from study_config import BASES, FINAL, MENU, ORDER, TEST

DEVELOPMENT = (TEST, FINAL)
NEW = ("trial11", "trial12", "trial13")
KEY = ["volume", "base", "target", "rep", "arrival"]
ABLATIONS = (
    "primary",
    "one_probe",
    "fixed_charge",
    "refund_only",
    "no_gate",
    "greedy",
    "half",
    "small_history",
    "fixed_tolerance",
)


def bank():
    history = pd.concat(
        [read(k) for k in ("molecular_development", "joint_menu", "confirmation_menu")]
    )
    assert history.cohort.nunique() == 8 and history.groupby("cohort").n.first().sum() == 245
    rng = np.random.default_rng(15910)
    rows = []
    for base, g in history.groupby("base"):
        scores = (
            g.pivot(index="arm", columns=["cohort", "rep"], values="rate").sort_index().to_numpy()
        )
        assert scores.shape == (16, 96) and np.isfinite(scores).all()
        for seed in range(100):
            picks = list(select(scores, rng, 2048))
            picks.extend(
                [("historical_best", np.argmax(scores.mean(1)), 0), ("uniform_half", 8, 0)]
            )
            for method, arm, draws in picks:
                assert draws <= 2048
                rows.append(dict(base=base, seed=seed, method=method, arm=arm, draws=draws))
    return pd.DataFrame(rows)


def verify():
    check_inputs()
    pd.testing.assert_frame_equal(bank(), read("recourse_decisions"))


def evaluate(name, rep, base, target, meta, samples, checked, compare_arms):
    groups = np.array_split(np.arange(len(meta)), 3)
    features = meta[["ne", "no"]].to_numpy()
    widths = meta.no.to_numpy() * 2
    full = forecast(features, target)
    small = forecast(features, target, 28)
    old = forecasts(features, target)
    hits = np.array(
        [s.first[target - 1] if len(s.first) >= target else 2 * base + 1 for s in samples]
    )
    fixed = int((hits <= base).sum())
    cap = len(meta) * base * FLAT + 4 * FEE_US
    prices, releases = [], []
    modes = ABLATIONS if target == QUOTA else ("primary", "one_probe", "fixed_charge", "no_gate")
    actions = {m: [] for m in modes}
    if target == QUOTA:
        actions.update({"original": [], "history_only": [], "pace": []})
    for ids in groups:
        batch = [samples[i] for i in ids]
        h = hits[ids]
        prices.append(np.sort(h[(h > base) & (h <= 2 * base)] - base) * FLAT)
        releases.append(np.maximum(0, base - h).sum() * FLAT)
        for m in modes:
            law = small if m == "small_history" else full
            act = action_for(batch, widths[ids], base, target, law.subset(ids), h, checked, m)
            actions[m].append(act)
        if target == QUOTA:
            act = admission_action(batch, base, target, old[ids], widths[ids], h, checked=checked)[
                0
            ]
            actions["original"].append(act)
            actions["pace"].append(act)
            updated = full.subset(ids).quantiles()
            act = admission_action(batch, base, target, updated, widths[ids], h, checked=checked)[0]
            actions["history_only"].append(act)
    once = fixed + (np.sort(np.concatenate(prices)).cumsum() <= FEE_US).sum()
    best = fixed + forward(ORDER, [np.r_[0, p.cumsum()] for p in prices], releases, FEE_US)
    assert np.all(best >= once) and np.all(best <= (hits <= 2 * base).sum())
    if compare_arms and target == QUOTA:
        for index, opening in enumerate(MENU):
            actions["arm" + str(index)] = [
                option(
                    [samples[i] for i in ids],
                    widths[ids],
                    base,
                    opening,
                    hits[ids],
                    set(),
                    adjust_tolerance,
                )
                for ids in groups
            ]
    rows = []
    for label, acts in actions.items():
        policy = "horizon" if label.startswith("arm") else label
        if label in ("original", "history_only"):
            policy = "admit_save"
        result = execute(ORDER, acts, prices, policy, cap, known_horizon=True)
        assert np.all(result["filled"] >= fixed) and np.all(result["improved"] <= best)
        assert np.all(result["spent"] <= cap / 1.0e6 + 1.0e-8)
        for ix, order in enumerate(ORDER):
            rows.append(
                dict(
                    volume=name,
                    n=len(meta),
                    rep=rep,
                    base=base,
                    target=target,
                    method=label,
                    arrival="-".join(map(str, order)),
                    reference=fixed,
                    once=once,
                    best=best[ix],
                    cap=cap / 1.0e6,
                    filled=result["filled"][ix],
                    spent=result["spent"][ix],
                    jobs=result["jobs"][ix],
                    blocked=int(result["skipped"][ix] > 0),
                )
            )
    return rows


def trial(task):
    name, rep, smoke, compare_arms = task
    meta = pd.read_csv(DATA / (name + ".csv"))
    assert 3 <= len(meta) <= 39 and meta.molecule.is_unique
    assert set(meta.molecule).isdisjoint(history_meta().molecule)
    samples = dataset(name, BASES[0], rep)[0]
    assert [x.molecule for x in samples] == meta.molecule.tolist()
    rows, checks, checked = [], [], set()
    targets = (QUOTA, 8000) if smoke else TARGETS
    for target in targets:
        for base in BASES:
            rows.extend(evaluate(name, rep, base, target, meta, samples, checked, compare_arms))
    series = {x.molecule: x for x in samples}
    for mol, base, target, work in sorted(checked):
        sample = series[mol]
        before = len(sample.delivered(base, target))
        got = sample.validate(work, 8670 + rep, target)
        assert got >= before and (work >= base or got == target)
        checks.append(
            dict(
                volume=name,
                rep=rep,
                molecule=mol,
                base=base,
                target=target,
                work=work,
                before=before,
                delivered=got,
            )
        )
    print(name, rep, len(checks), "verified", flush=True)
    return rows, checks


def summarize(rows, decisions):
    assert not rows.duplicated(KEY + ["method"]).any()
    keys = ["volume", "target", "base", "method"]
    ref = rows.query('method=="primary"')[KEY + ["filled"]].rename(columns={"filled": "primary"})
    paired = rows.merge(ref, on=KEY, validate="many_to_one")
    assert len(rows) == len(paired)
    paired["win"] = paired.primary > paired.filled
    paired["loss"] = paired.primary < paired.filled
    paired["at_best"] = paired.filled == paired.best
    metrics = [
        "n",
        "reference",
        "once",
        "best",
        "filled",
        "spent",
        "cap",
        "jobs",
        "blocked",
        "at_best",
        "win",
        "loss",
        "primary",
    ]
    result = paired.groupby(keys, as_index=False)[metrics].mean()
    arms = result.method.str.startswith("arm")
    if not arms.any():
        return result
    by_arm = result[arms].copy()
    by_arm["arm"] = by_arm.method.str.slice(3).astype(int)
    selected = decisions.merge(by_arm.drop(columns="method"), on=["base", "arm"])
    assert selected.groupby(keys).size().eq(100).all()
    peers = selected.groupby(keys, as_index=False)[metrics].mean()
    return pd.concat([result[~arms], peers], ignore_index=True)


def main(stage, volume):
    if stage in ("history-pilot", "history"):
        histories(stage == "history-pilot")
        return
    pilot = stage in ("pilot", "smoke")
    test = stage in ("smoke", "full")
    if test:
        verify()
        assert volume in NEW
    volumes = [volume] if test else DEVELOPMENT
    tasks = [(v, r, pilot, True) for v in volumes for r in range(1 if pilot else 12)]
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(trial, tasks))
    data, checks = [pd.DataFrame([row for pair in results for row in pair[k]]) for k in range(2)]
    if not test:
        for name, stem in zip(DEVELOPMENT, ("ninth_revision", "tenth")):
            actual = data.query('volume==@name and target==2000 and method=="original"')
            old = read(stem).query('target==2000 and method=="scheduled" and rep in @actual.rep')
            fields = ["rep", "base", "arrival", "filled", "spent", "blocked", "best"]
            pd.testing.assert_frame_equal(
                actual[fields].reset_index(drop=True), old[fields].reset_index(drop=True)
            )
        if (DATA / "../../../results/study/quota_recourse_development.csv").exists():
            known = read("recourse_development")
            known = known[known.rep.isin(data.rep) & known.target.isin(data.target)]
            direct = data[~data.method.str.startswith("arm")]
            pd.testing.assert_frame_equal(
                direct.reset_index(drop=True), known.reset_index(drop=True)
            )
    table = summarize(data, bank())
    print(
        table.query("target==2000")
        .pivot(index=["volume", "base"], columns="method", values="filled")
        .round(3)
        .to_string()
    )
    print(
        table.query('method=="primary"')[
            ["volume", "target", "base", "reference", "filled", "best", "spent", "cap", "blocked"]
        ]
        .round(3)
        .to_string(index=False)
    )
    if not pilot:
        stem = "quota_recourse_" + (volume if test else "comparison")
        save(data, stem)
        save(checks, stem + "_checks")
        save(table, stem + "_summary")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["history-pilot", "history", "pilot", "revision", "smoke", "full"]
    )
    parser.add_argument("volume", nargs="?", choices=NEW)
    args = parser.parse_args()
    main(args.stage, args.volume)
