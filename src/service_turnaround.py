"""Apply the historical delay allowance before making a new inspection."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import permutations
import os
from pathlib import Path

import numpy as np
import pandas as pd

from publication_data import service_input

from quota_distinct import Sequence
from quota_recourse_audit import elapsed
from quota_wall_clock import allowance
from service_control import FEE, UNIT
from service_trials import prepare, plan, audit, write

SERVICE = Path(__file__).resolve().parents[1] / 'results' / 'service'


@lru_cache(None)
def charges():
    values = allowance()
    assert len(values) == 7 and np.all(np.diff(values) >= 0)
    return values


def operations(name, rep, base):
    meta, law = prepare(name)
    ops = []
    for i, subset in enumerate(np.array_split(np.arange(len(meta)), 3)):
        block = meta.iloc[subset]
        samples = [Sequence(int(m),156881+100*int(m)+rep) for m in block.molecule]
        features = block[['ne','no']].to_numpy()
        local = law.subset(subset)
        nominal = plan(local,base,38000+i+base)
        operation, _ = audit(samples,features,features[:,1]*2,local,base,nominal)
        ops.append(operation)
    return meta, ops


def replay(job):
    name, rep, base = job
    meta, ops = operations(name, rep, base)
    rows = []
    for order in permutations(range(3)):
        for method in ['rigid','search','search_probe']:
            for timed in [False, True]:
                balance = FEE
                extra = fixed = filled = 0
                for step, i in enumerate(order):
                    remaining = 2-step
                    reserve = remaining*FEE
                    if timed:
                        # The current batch can need two more launches than fixed service.
                        reserve = max(reserve, int(charges()[extra+2]))
                    metrics, paid, before, after = ops[i](method,balance,remaining,FEE,reserve)
                    balance = metrics['after']
                    extra += metrics['jobs']-1
                    fixed += metrics['fixed']
                    filled += metrics['filled']
                    if timed and (paid > base).any():
                        assert balance >= charges()[extra]
                cap = (len(meta)*base*UNIT + 4*FEE)/1e6
                rows.append(dict(volume=name, rep=rep, base=base, arrival='-'.join(map(str,order)),
                                 method=method, timed=timed, cap=cap, spent=cap-balance/1e6,
                                 reference=fixed, filled=filled, jobs=3+extra))
    return rows


def main(pilot, workers):
    names = ['prospective'] if pilot else ['extension'+str(i) for i in range(12)]
    jobs = [(name, rep, base) for name in names for rep in range(1 if pilot else 12)
            for base in (100000,250000)]
    with ProcessPoolExecutor(min(workers,len(jobs))) as pool:
        rows = pd.DataFrame([row for block in pool.map(replay,jobs) for row in block])
    idx = ['volume','base','rep','arrival','method']
    reference = pd.read_csv(service_input(('development.csv' if pilot else 'confirm.csv')))
    check = rows[~rows.timed].set_index(idx)[['jobs','filled','spent']]
    expected = reference.groupby(idx)[['jobs','filled','spent']].sum().loc[check.index]
    pd.testing.assert_frame_equal(check,expected)
    timings = []
    for (method,timed), data in rows.groupby(['method','timed']):
        timings.append(elapsed(data).assign(method=method,timed=timed))
    timing = pd.concat(timings,ignore_index=True)
    keys = ['base','method','timed','volume']
    stats = rows.groupby(keys)[['filled','jobs','spent']].mean()
    stats = stats.join(timing.groupby(keys)[['saved_s','faster','both']].mean())
    print('Reserves in microseconds',charges())
    print(stats.groupby(level=[0,1,2]).agg({'filled':'sum','jobs':'sum','spent':'sum',
            'saved_s':'sum','faster':'mean','both':'mean'}).round(4).to_string())
    if not pilot:
        write(rows,'turnaround')
        write(timing,'turnaround_trace')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['pilot','full'])
    parser.add_argument('--workers',type=int,default=min(5,max(1,(os.cpu_count() or 1)//2)))
    args = parser.parse_args()
    main(args.stage=='pilot',args.workers)
