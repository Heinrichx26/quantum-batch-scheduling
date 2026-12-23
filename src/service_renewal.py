"""Restore one inspection fee at a batch boundary, charging only the shortfall."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
import os

import numpy as np
import pandas as pd

from quota_distinct import Sequence
from service_control import FEE, GOAL, UNIT
from publication_data import service_input
from service_trials import BASES, write
from service_turnaround import operations

METHODS = ['protected', 'search_probe', 'no_weight']
KEY = ['volume', 'base', 'rep', 'arrival', 'method']


def replay(job):
    name, rep, base = job
    meta, ops = operations(name, rep, base)
    rows = []
    suffix = {}
    groups = np.array_split(meta.molecule.to_numpy(), len(ops))

    def single_launch_gain(remaining):
        # Give the comparator the same full fee and perfect future information.
        if remaining not in suffix:
            costs = []
            for index in remaining:
                for key in groups[index]:
                    seq = Sequence(int(key), 156881 + 100*int(key) + rep)
                    if len(seq.first) >= GOAL:
                        hit = seq.first[GOAL-1]
                        if base < hit <= 2*base:
                            costs.append((hit-base)*UNIT)
            suffix[remaining] = int((np.cumsum(sorted(costs)) <= FEE).sum())
        return suffix[remaining]

    for order in permutations(range(len(ops))):
        for method in METHODS:
            cash = FEE
            one_extra = 0
            deposit = events = filled = jobs = 0
            for step, batch in enumerate(order):
                gap = max(0, FEE - cash)
                if gap:
                    assert events == 0
                    one_extra = single_launch_gain(order[step:])
                deposit += gap
                events += int(gap > 0)
                cash += gap
                future = len(order) - step - 1
                metrics, _, _, _ = ops[batch](method, cash, future, FEE, future * FEE)
                cash = metrics['after']
                filled += metrics['filled']
                jobs += metrics['jobs']
            rows.append(dict(volume=name, base=base, rep=rep, arrival='-'.join(map(str, order)),
                             method=method, deposit_us=deposit, events=events, filled=filled,
                             jobs=jobs, final_us=cash, one_extra=one_extra))
    return rows


def main(pilot, workers):
    names = ['extension' + str(i) for i in range(1 if pilot else 12)]
    reps = [4] if pilot else range(12)
    tasks = [(name, rep, base) for name in names for rep in reps for base in BASES]
    with ProcessPoolExecutor(min(workers, len(tasks))) as pool:
        paths = pd.DataFrame([row for batch in pool.map(replay, tasks) for row in batch])
    original = pd.read_csv(service_input('confirm.csv'))
    original['lost'] = original.balance < original.fee
    paths = paths.merge(original.groupby(KEY, sort=False).agg(
        original_full=('filled', 'sum'), original_jobs=('jobs', 'sum'),
        original_final_us=('after', 'last'), lost=('lost', 'any')),
        on=KEY, how='left', validate='one_to_one')
    assert paths.lost.eq(paths.deposit_us > 0).all()
    paths['extra_full'] = paths.filled - paths.original_full
    paths['extra_use_us'] = paths.deposit_us + paths.original_final_us - paths.final_us
    unchanged = paths[~paths.lost]
    assert unchanged.extra_full.eq(0).all() and unchanged.extra_use_us.eq(0).all()
    assert unchanged.jobs.eq(unchanged.original_jobs).all()
    metrics = ['original_full', 'filled', 'extra_full', 'deposit_us', 'extra_use_us']
    means = paths.groupby(['base', 'method', 'volume'])[metrics].mean()
    totals = means.groupby(level=['base', 'method']).sum()
    totals[['deposit_us', 'extra_use_us']] /= 1e6
    print(totals.rename(columns={'deposit_us':'deposit_s', 'extra_use_us':'extra_use_s'}).round(4).to_string())
    print(paths.groupby(['base', 'method'])[['lost','events','one_extra','extra_full']].sum().to_string())
    if not pilot:
        write(paths, 'renewal')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['pilot','full'])
    parser.add_argument('--workers', type=int, default=min(5, max(1, (os.cpu_count() or 1)//2)))
    args = parser.parse_args()
    main(args.stage == 'pilot', args.workers)
