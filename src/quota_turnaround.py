from functools import lru_cache
from time import perf_counter

import numpy as np
import pandas as pd

from quota_audit import read
from quota_budget import allocate, curves
from quota_distinct import DATA, QUOTA, Sequence
from quota_envelope import limits
from quota_latency import delays
from quota_reserve import TICK, first_stages
from study_config import FEE, ROOT, UNIT

PLANNING = 1.0
DEVICE = "ibm_aachen"
PROFILES = ("delivery", "device", "median", "q90", "q95", "maximum")


def split_clock():
    meta = pd.read_csv(ROOT / "data/vqe/calculations.csv").set_index("calculation_id")
    starts = pd.to_datetime(meta.calculation_submitted_at, utc=True)
    finishes = pd.to_datetime(meta.calculation_finished_at, utc=True)
    clock = {}
    for backend, run, windows in delays():
        clock.setdefault(backend, []).append((run, windows))
    for backend, series in clock.items():
        series.sort(key=lambda item: starts[item[0]])
        split = len(series) // 2
        train, test = series[:split], series[split:]
        train = [(r, x) for r, x in train if finishes[r] <= starts[test[0][0]]]
        assert train and test and not set(r for r, _ in train) & set(r for r, _ in test)
        yield backend, train, test


@lru_cache(None)
def calibration():
    table = []
    for backend, train, test in split_clock():
        for jobs in [1, 2, 3]:
            extra = np.concatenate([w[:, 1:jobs].sum(1) for _, w in train])
            weights = np.concatenate([np.full(len(w), 1.0 / len(w)) for _, w in train])
            idx = extra.argsort()
            cum = np.cumsum(weights[idx])
            quantiles = np.searchsorted(cum, np.array([0.5, 0.9, 0.95]) * cum[-1])
            median, q90, q95 = extra[idx[quantiles]]
            table.append(
                dict(
                    backend=backend,
                    jobs=jobs,
                    median=median,
                    q90=q90,
                    q95=q95,
                    maximum=extra.max(),
                    train_runs=len(train),
                    test_runs=len(test),
                    train_windows=len(extra),
                    test_windows=sum(len(w) for _, w in test),
                )
            )
    return pd.DataFrame(table).set_index(["backend", "jobs"])


def capacity(release, jobs, wait):
    monetary = release + int(np.floor((2 - jobs) * FEE / UNIT))
    if wait is None:
        return monetary
    robust = release - int(np.ceil(((jobs - 1) * FEE + wait) / UNIT))
    return min(monetary, robust)


@lru_cache(None)
def released_per_request(base):
    data = read("economy_sample_lanes")
    orders = data[data.method.eq("reserve") & data.base.eq(base)]
    assert orders.molecule.nunique() == 28 and orders.rep.nunique() == 12
    seconds = (base - orders.work).clip(lower=0) * UNIT
    return np.quantile(seconds.groupby(orders.rep).mean(), 0.1, method="lower")


@lru_cache(None)
def prewarm():
    # Compile numerical kernels before measuring steady-state controller cost.
    f = curves(np.array([1.0]), np.array([2.0]), np.array([1]), np.array([200]))
    allocate(f[:, ::TICK], np.array([0]), np.array([2]), 1)


def plan(series, base):
    prewarm()
    backends = calibration().index.levels[0]
    # This dispatch is decided from batch size and history, before any call.
    predicted = len(series) * released_per_request(base)
    screen = {
        b: predicted >= 2 * FEE + PLANNING + calibration().loc[(b, 3), "q90"] for b in backends
    }
    for backend in backends:
        if not screen[backend]:
            yield backend, "screened", np.full(len(series), base), 1, 0.0, 0, 0
    tick = perf_counter()
    used, waves, seen, a, b, spare = first_stages(series, base, base // 2, FEE, "release")
    active = seen < QUOTA
    floor = np.where(active, base, used)
    release = int((base - floor).sum())
    jobs = waves + int(active.any())
    if active.any():
        assert capacity(release, jobs, None) == spare
        lo = base - used[active]
        assert (lo % TICK == 0).all()
        f = curves(a[active], b[active], QUOTA - seen[active], lo + min(base, spare))[:, ::TICK]
        lower = lo // TICK
    shared = perf_counter() - tick
    cache = {}
    for backend in backends:
        for profile in PROFILES:
            wait = None
            if profile == "device":
                wait = 0.0
            elif profile != "delivery":
                wait = PLANNING + calibration().loc[(backend, jobs), profile]
            room = max(0, capacity(release, jobs, wait))
            units = room // TICK if active.any() else 0
            if units not in cache:
                tick = perf_counter()
                work = floor.copy()
                if units:
                    upper = lower + min(units, base // TICK)
                    order, gap = allocate(f, lower, upper, int(lower.sum() + units))
                    assert -1.0e-6 <= gap <= 1.000001
                    work[active] = used[active] + order * TICK
                elapsed = shared + perf_counter() - tick
                cache[units] = work, elapsed
            work, elapsed = cache[units]
            submitted = waves + int((work > used).any())
            assert submitted <= jobs and (work >= floor).all() and (work - floor).sum() <= room
            yield backend, profile, work, submitted, elapsed, release, room
            if profile == "q90" and screen[backend]:
                yield backend, "screened", work, submitted, elapsed, release, room


def replay(series, source, rep, base):
    n = len(series)
    fixed = n * base * UNIT + FEE
    # Complete every decision before consulting first hits or held-out delays.
    plans = list(plan(series, base))
    trigger = np.array(
        [x.first[QUOTA - 1] if len(x.first) >= QUOTA else 2 * base + 1 for x in series]
    )
    bound = limits(trigger, base)
    increments = np.sort(trigger[(trigger > base) & (trigger <= 2 * base)] - base).cumsum()
    free = np.sort(trigger[trigger <= 2 * base]).cumsum()
    unrestricted = np.count_nonzero(free <= n * base + int(FEE / UNIT))
    assert unrestricted >= bound["envelope"]
    rows = []
    checked = set()
    for backend, method, work, jobs, cpu, release, room in plans:
        paid = FEE * jobs + UNIT * work.sum()
        assert paid <= fixed + FEE + 1e-8 and ((work >= base) | (work >= trigger)).all()
        assert (work <= 2 * base).all() and work.sum() < 10000000
        assert sum(w * x.bits.shape[1] for w, x in zip(work, series)) <= 4700000000
        if backend == DEVICE:
            for x, w in zip(series, work):
                if (x.molecule, w) in checked:
                    continue
                before = x.delivered(base)
                assert np.array_equal(x.delivered(w)[: len(before)], before)
                assert x.validate(w, 8293 + rep) == min(QUOTA, x.new(w))
                checked.add((x.molecule, w))
        filled = np.count_nonzero(work >= trigger)
        residual = bound["reference"] + np.count_nonzero(increments <= room)
        assert (
            bound["reference"] <= filled <= residual <= unrestricted and filled <= bound["envelope"]
        )
        requirement = 0.0
        fixed_branch = method == "screened" and jobs == 1 and cpu == 0.0
        if method not in ("delivery", "device") and not fixed_branch:
            quantile = "q90" if method == "screened" else method
            requirement = PLANNING + calibration().loc[(backend, jobs), quantile]
        certified = fixed - paid >= requirement - 1.0e-8
        if method != "delivery" and not certified:
            assert not room
        rows.append(
            dict(
                cohort=source,
                rep=rep,
                base=base,
                n=n,
                method=method,
                backend=backend,
                fixed=fixed,
                spent=paid,
                shots=work.sum(),
                jobs=jobs,
                filled=filled,
                slack=fixed - paid,
                release=release,
                room=room,
                residual=residual,
                unrestricted=unrestricted,
                controller_s=cpu,
                required_s=requirement,
                fixed_branch=fixed_branch,
                sufficient=certified,
                **bound,
            )
        )
    return rows


def run(job):
    source, rep = job
    meta = pd.read_csv(DATA / (source + ".csv"))
    ids = meta[meta.split.eq("test")].molecule if source == "sample" else meta.molecule
    assert len(ids) <= 39 and ids.is_unique
    series = [Sequence(k, 156881 + 100 * k + rep) for k in ids]
    return [row for base in [100000, 250000] for row in replay(series, source, rep, base)]
