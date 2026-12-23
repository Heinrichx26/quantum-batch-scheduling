"""Transfer the historical selectors and prices to the additional streams."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import permutations
import os
from pathlib import Path

import numpy as np
import pandas as pd

from quota_distinct import Sequence
from quota_holdout_peers import option
from quota_oacp_test import build
from quota_recourse import adjust_tolerance
from quota_recourse_test import MENU
from service_control import GOAL, UNIT, FEE
from service_trials import prepare, write

STUDY = Path(__file__).resolve().parents[1] / 'results' / 'study'
KEYS = ['volume','base','rep','arrival']


@lru_cache(None)
def prices(base):
    table = pd.read_csv(STUDY/'quota_oacp_parameters.csv')
    return list(table[table.base == base].itertuples())


def run(job):
    name, rep, base = job
    frame, law = prepare(name)
    samples = [Sequence(int(m),156881+100*int(m)+rep) for m in frame.molecule]
    hits = np.array([s.first[GOAL-1] if len(s.first)>=GOAL else 1500001 for s in samples])
    widths = 2*frame.no.to_numpy()
    fixed = int(sum(hits <= base))
    groups = np.array_split(np.arange(len(samples)),3)
    blocks = [[samples[i] for i in ids] for ids in groups]
    checked = set()
    budget = len(samples)*base*UNIT + 4*FEE
    records = []

    def record(order, method, count, cash, jobs):
        assert cash >= 0 and count >= fixed and 3 <= jobs <= 9
        records.append(dict(volume=name, base=base, rep=rep, arrival='-'.join(map(str,order)),
                            method=method, filled=count, spent=(budget-cash)/1e6, jobs=jobs))

    for index, opening in enumerate(MENU):
        actions = [option(block,widths[ids],base,opening,hits[ids],checked,adjust_tolerance)
                   for block,ids in zip(blocks,groups)]
        for order in permutations(range(3)):
            cash = FEE
            count = jobs = 0
            for step,i in enumerate(order):
                filled,change,calls = actions[i](cash,'horizon',step==2,2-step)
                cash += change
                assert cash >= 0
                count += filled
                jobs += calls
            record(order,'arm'+str(index),count,cash,jobs)
    actions = [build(block,widths[ids],base,law.subset(ids),hits[ids],checked)
               for block,ids in zip(blocks,groups)]
    unit = base*UNIT
    for choice in prices(base):
        for order in permutations(range(3)):
            cash = FEE
            count = jobs = 0
            price = choice.initial/unit
            for step,i in enumerate(order):
                filled,cash,calls,price,_ = actions[i](cash,2-step,choice.method,price,choice.eta/unit**2)
                count += filled
                jobs += calls
            record(order,choice.method,count,cash,jobs)
    return records


def compare(data):
    decisions = pd.read_csv(STUDY/'quota_recourse_decisions.csv')
    metrics = ['filled','spent','jobs']
    per_method = data.groupby(['volume','base','method'])[metrics].mean().reset_index()
    mask = per_method.method.str.startswith('arm')
    arms = per_method[mask].copy()
    arms['arm'] = arms.method.str[3:].astype(int)
    chosen = decisions.merge(arms.drop(columns='method'),on=['base','arm'])
    groups = chosen.groupby(['volume','base','method'])
    assert (groups.size()==100).all()
    summary = pd.concat([groups[metrics].mean().reset_index(),per_method[~mask]],ignore_index=True)
    print(summary.groupby(['base','method'])[metrics].sum().round(4).to_string())
    best = data[data.method.str.startswith('arm')].groupby(KEYS).filled.max()
    print('Best in menu',best.groupby(level=['volume','base']).mean().groupby(level='base').sum())
    return summary


def main(pilot,workers):
    names = ['trial11'] if pilot else ['extension'+str(i) for i in range(12)]
    tasks = [(name,r,base) for name in names for r in range(1 if pilot else 12)
             for base in (100000,250000)]
    rows = []
    with ProcessPoolExecutor(min(len(tasks),workers)) as pool:
        for i, result in enumerate(pool.map(run,tasks),1):
            rows.extend(result)
            if i%48 == 0:
                print(i,len(tasks),flush=True)
    data = pd.DataFrame(rows)
    assert len(data)==108*len(tasks)
    if pilot:
        menu = pd.read_csv(STUDY/'quota_recourse_trial11.csv')
        pricing = pd.read_csv(STUDY/'quota_oacp_paths.csv')
        original = pd.concat([menu[menu.target==GOAL],pricing],ignore_index=True)
        idx = KEYS+['method']
        observed = data.set_index(idx)
        expected = original.set_index(idx).loc[observed.index,observed.columns]
        pd.testing.assert_frame_equal(observed,expected,check_dtype=False)
    summary = compare(data)
    if not pilot:
        write(data,'peers')
        write(summary,'peers_summary')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['pilot','full'])
    parser.add_argument('--workers',type=int,default=min(5,max(1,(os.cpu_count() or 1)//2)))
    args = parser.parse_args()
    main(args.stage=='pilot',args.workers)
