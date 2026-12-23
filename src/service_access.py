"""Bound the gain enabled by a first feedback fee on each workload partition."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
import os

import numpy as np
import pandas as pd

from quota_distinct import Sequence
from service_account_report import DATA, KEYS, access_bounds
from service_accounts import shuffled_stream
from service_control import FEE, GOAL, UNIT
from service_frontier import minimum, prices
from service_trials import write


def stream_limits(job):
    name, rep = job
    hits = []
    for molecule in shuffled_stream(name).molecule:
        sample = Sequence(int(molecule), 156881 + 100 * int(molecule) + rep)
        hits.append(sample.first[GOAL-1] if len(sample.first) >= GOAL else np.inf)
    times = np.array(hits)
    batches = np.array_split(np.arange(len(times)), 3)
    rows = []
    for base in (100000, 150000, 250000):
        releases, costs = prices(times, base, batches)
        supplements = np.sort(times[(times > base) & (times <= 2 * base)] - base)
        static = np.cumsum(supplements) * UNIT
        fixed = int((times <= base).sum())
        one = fixed + int((static <= FEE).sum())
        for order in permutations(range(3)):
            needed = minimum(releases, costs, order)[1:]
            assert np.all(np.diff(needed) >= 0)
            assert np.array_equal(needed[needed < FEE], static[static < FEE])
            assert fixed + int((needed < FEE).sum()) == one
            bound = fixed + int((needed <= FEE).sum())
            rows.append(dict(volume=name, rep=rep, arrival='-'.join(map(str, order)),
                             base=base, fixed=fixed, one=one, bound=bound))
    return rows


def main(pilot, workers):
    sources = []
    for study in ('regroup', 'transfer'):
        ledger = pd.read_csv(DATA / (study + '.csv'))
        reserve = ledger[ledger.method.eq('protected')]
        if pilot:
            reserve = reserve[reserve.rep.eq(reserve.rep.min())]
        counts = reserve.groupby(KEYS, as_index=False)[['filled', 'fixed']].sum()
        sources.append(counts.assign(study=study))
    paths = pd.concat(sources, ignore_index=True)
    jobs = paths[['volume', 'rep']].drop_duplicates()
    tasks = list(jobs.itertuples(index=False, name=None))
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
        rows = [row for group in pool.map(stream_limits, tasks) for row in group]
    result = paths.merge(pd.DataFrame(rows), on=KEYS + ['fixed'], validate='one_to_one')
    assert len(result) == len(paths) == (432 if pilot else 5184)
    access_bounds(result, pilot=pilot)
    if not pilot:
        write(result, 'access')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('stage', choices=['pilot', 'full'])
    cli.add_argument('--workers', type=int, default=min(6, max(1, (os.cpu_count() or 1)//2)))
    args = cli.parse_args()
    main(args.stage == 'pilot', args.workers)
