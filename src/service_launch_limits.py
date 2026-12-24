"""Hard limits on extra submissions in the molecular replay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path
import os

import numpy as np
import pandas as pd

from quota_distinct import Sequence, DATA
from quota_online_replay import serve
from quota_recourse import forecast
from service_control import FEE, GOAL, TICK, UNIT, posteriors, purchases, settle
from service_frontier import prices
from service_launch_check import backward
from publication_data import service_input as input_path
from service_trials import plan

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'service'
KEYS = ['base', 'volume', 'rep', 'arrival']


def ceilings(releases, costs, order, fee=FEE):
    """Greatest number of extra deliveries under each hard stream limit."""
    horizon = len(order)
    # Keep each initial cap separate. A short order needs a possible repair
    # even on a path where that launch turns out to be unnecessary.
    answers = []
    for cap in range(horizon + 1):
        states = {(0, cap): fee}
        for batch in order:
            updated = {}
            for (count, slots), credit in states.items():
                for extra, price in enumerate(costs[batch]):
                    prepaid = credit - price
                    options = [(slots, prepaid)]
                    if slots and credit >= fee:
                        if prepaid >= fee:
                            options.append((slots, prepaid + releases[batch]))
                        if extra:
                            options.append((slots - 1, prepaid + releases[batch] - fee))
                    for remaining, balance in options:
                        key = (count + extra, remaining)
                        if balance >= 0 and balance > updated.get(key, -1):
                            updated[key] = balance
            states = updated
        answers.append(max(count for count, _ in states))
    return np.array(answers)


def prepaid_order(law, base, cash, future):
    """Forecast the incremental chance of completion using arrival features alone."""
    steps = base // TICK
    mass = np.zeros((len(law.times), steps + 1))
    for i, (times, weights) in enumerate(zip(law.times, law.weights)):
        feasible = (times > base) & (times <= 2 * base)
        index = (times[feasible] - base) // TICK
        np.add.at(mass[i], index, weights[feasible])
    extra = settle(mass.cumsum(axis=1), cash // (TICK * UNIT), future)
    return base + TICK * extra


@lru_cache(maxsize=512)
def search_opening(base, features):
    law = forecast(np.array(features), GOAL)
    first, _, value = plan(law, base, 38000 + base)
    return first, value


def two_launch(law, base, cash, future, rule, slots, features):
    """Use at most one response per batch to decide on a shared settlement."""
    if rule == 'single':
        yield from purchases(law, base, cash, future, method='single')
        return
    if slots == 0 or cash < FEE:
        yield prepaid_order(law, base, cash, future)
        return
    if rule == 'half':
        first = np.full(len(law.times), base // 2, dtype=int)
    elif rule == 'search':
        first, value = search_opening(base, tuple(map(tuple, features)))
        if value <= 1e-8 and cash > (future + 1) * FEE:
            first = np.full(len(law.times), min(50000, base // 2), dtype=int)
    else:
        starter = purchases(law, base, cash, future, method='no_screen')
        first = next(starter)
        starter.close()
    seen, singletons = yield first
    if np.all(first == base) and cash <= (future + 1) * FEE:
        return
    live, curves, _, _ = posteriors(first, seen, singletons, base)
    if not len(live):
        return
    final = np.where(seen >= GOAL, first, base)
    funds = int(cash + (base - final).sum() * UNIT - FEE)
    assert funds >= 0
    hold = min(future, slots - 1)
    reserve = max(0, funds - hold * FEE) // (TICK * UNIT)
    order = settle(curves, reserve, future)
    if hold > 1:
        smaller = max(0, funds - FEE) // (TICK * UNIT)
        alternative = settle(curves, smaller, future)
        rows = np.arange(len(live))
        if (curves[rows, alternative] - curves[rows, order]).sum() > 0.5:
            order = alternative
    final[live] += TICK * order
    if (final > first).any():
        yield final - first


def workloads(index, regrouped):
    meta = pd.read_csv(DATA / 'all_new.csv')
    if regrouped:
        rng = np.random.default_rng(237441 + index)
        meta = meta.iloc[rng.permutation(len(meta))]
    for group, ids in enumerate(np.array_split(np.arange(len(meta)), 12)):
        if regrouped:
            yield f'shuffle_{index}_{group}', meta.iloc[ids], index + 12
        elif group == index:
            for rep in range(12):
                yield f'extension{index}', meta.iloc[ids], rep


def replay(task):
    volume, meta, rep, regrouped = task
    stream = meta.molecule.to_numpy()
    features = meta[['ne', 'no']].to_numpy()
    samples = [Sequence(int(m), 156881 + 100 * int(m) + rep) for m in stream]
    hits = np.array([s.first[GOAL-1] if len(s.first) >= GOAL else 1500001 for s in samples])
    groups = np.array_split(np.arange(len(stream)), 3)
    laws = [forecast(features[ids], GOAL) for ids in groups]
    rows = []
    for base in ((100000, 150000, 250000) if regrouped else (100000, 250000)):
        release, costs = prices(hits, base, groups)
        cache = {}
        fixed = int((hits <= base).sum())
        for order in permutations(range(3)):
            ceiling = ceilings(release, costs, order) + fixed
            required = backward(release, costs, order, FEE)
            for cap, amounts in enumerate(required):
                best = max(k for k, amount in enumerate(amounts) if amount <= FEE)
                assert best + fixed == ceiling[cap]
            assert np.all(np.diff(ceiling) >= 0)
            row = dict(volume=volume, base=base, rep=rep,
                       arrival='-'.join(map(str, order)), fixed=fixed)
            for cap, value in enumerate(ceiling):
                row['cap' + str(cap)] = value
            for rule, cap in [('single', 3), ('half', 3), ('search', 3), ('reserve', 3),
                              ('reserve', 2), ('reserve', 1), ('reserve', 0)]:
                cash, count, slots = FEE, 0, cap
                for step, index in enumerate(order):
                    ids = groups[index]
                    future = 2 - step
                    effective = min(slots, future + 1)
                    key = (index, rule, cash, future, effective)
                    if key not in cache:
                        def controller(context, allocation, balance, remaining):
                            return two_launch(laws[index], allocation, balance, remaining, rule, effective, context)

                        cache[key] = serve([samples[i] for i in ids], features[ids], base,
                                           cash, future, 'metered', 0, controller=controller)
                    full, jobs, after, spent, _ = cache[key]
                    assert after == cash + FEE + len(ids) * base * UNIT - spent
                    cash = after
                    slots -= jobs - 1
                    assert 1 <= jobs <= 2 and cash >= 0 and slots >= 0
                    count += full
                assert fixed <= count <= ceiling[cap]
                name = rule + str(cap)
                row[name] = count
                row[name + '_extra'] = cap - slots
                row[name + '_spent'] = (FEE * 4 + len(stream) * base * UNIT - cash) / 1e6
            rows.append(row)
    return rows


def report(frame, pilot, regrouped):
    table = 'access.csv' if regrouped else 'frontier.csv'
    reference = pd.read_csv(input_path(table)).set_index(KEYS)
    rows = frame.set_index(KEYS)
    expected = 5184 if regrouped else 1728
    if pilot:
        expected = 36 if regrouped else 24
    assert rows.index.is_unique and len(rows) == expected
    chosen = reference.loc[rows.index]
    for label in ('reserve0', 'reserve1', 'reserve2', 'reserve3', 'search3', 'single3', 'half3'):
        cap = int(label[-1])
        assert rows[label + '_extra'].between(0, cap).all()
        assert rows[label].between(rows.fixed, rows['cap' + str(cap)]).all()
    for col, original in [('fixed', 'fixed'), ('cap0', 'one'), ('cap3', 'bound')]:
        np.testing.assert_array_equal(rows[col], chosen[original])
    if not regrouped:
        table = pd.read_csv(input_path('confirm.csv'))
        single = table[table.method == 'single'].groupby(KEYS).filled.sum()
        np.testing.assert_array_equal(rows.single3, single.loc[rows.index])
    print('Matched ceilings and passed debit checks on', len(rows), 'paths')
    for base, batch in rows.join(chosen[['filled']]).groupby(level='base'):
        grouping = 'rep' if regrouped else 'volume'
        means = batch.groupby(level=grouping).mean()
        totals = means.sum() * (12 / len(means) if regrouped else 1)
        print(base, totals.round(5).to_dict())
        for rule in ('half3', 'single3', 'search3'):
            diff = means.reserve3 - means[rule]
            print('reserve vs', rule, 'wins, ties, losses', (diff > 0).sum(),
                  (diff == 0).sum(), (diff < 0).sum())
        for k in (1, 2, 3):
            bound = 'cap' + str(k)
            policy = 'reserve' + str(k)
            full_gap = totals.cap3 - totals.cap0
            if not full_gap or totals.filled <= totals.reserve0:
                continue
            upper = min(1., (totals[bound] - totals.reserve0) / (totals.filled - totals.reserve0))
            print(k, 'online upper bound', upper, 'hindsight fraction', (totals[bound]-totals.cap0)/full_gap,
                  'online lower bound', (totals[policy]-totals.cap0)/full_gap,
                  'ceiling matches', int((batch[bound] == batch.cap3).sum()))
        if not pilot and not regrouped:
            idx = np.array(list(combinations(range(12), 6)))
            for goal in ['filled', 'cap1', 'cap2', 'reserve2', 'reserve3']:
                baseline = 'fixed' if goal == 'filled' else 'cap0'
                upper = 'filled' if goal == 'filled' else 'cap3'
                bottom = 'cap0' if goal == 'filled' else goal
                denominator = (means[upper]-means[baseline]).to_numpy()[idx].sum(1)
                numerator = (means[bottom]-means[baseline]).to_numpy()[idx].sum(1)
                assert (denominator > 0).all()
                ratio = numerator / denominator
                if goal == 'filled':
                    ratio = 1 - ratio
                print(goal, 'six-stream range', ratio.min(), ratio.max())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('pilot', 'full', 'report'))
    parser.add_argument('--regrouped', action='store_true')
    parser.add_argument('--workers', type=int, default=min(4, max(1, (os.cpu_count() or 1)//4)))
    args = parser.parse_args()
    if args.stage == 'report':
        for grouped, name in [(False, 'launch_limits.csv'), (True, 'launch_regrouped.csv')]:
            report(pd.read_csv(input_path(name)), False, grouped)
        return
    pilot = args.stage == 'pilot'
    count = 24 if args.regrouped else 12
    tasks = [(label, data, rep, args.regrouped) for i in range(count)
             for label, data, rep in workloads(i, args.regrouped)]
    if pilot:
        records = [row for task in (tasks[0], tasks[12]) for row in replay(task)]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            records = [row for group in pool.map(replay, tasks) for row in group]
    frame = pd.DataFrame(records)
    report(frame, pilot, args.regrouped)
    if not pilot:
        target = RESULTS / ('launch_regrouped.csv' if args.regrouped else 'launch_limits.csv')
        target.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(target.with_suffix('.part'), index=False)
        target.with_suffix('.part').replace(target)


if __name__ == '__main__':
    main()
