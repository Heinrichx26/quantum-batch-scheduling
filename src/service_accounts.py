"""Compare authorizations, draws, spending and delivery on the same response paths."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import permutations
import os

import numpy as np
import pandas as pd

from quota_distinct import Sequence, DATA
from quota_recourse import forecast
from quota_online_replay import serve
from service_control import FEE, UNIT, GOAL, purchases
from service_trials import prepare, audit, plan, BASES, write
from service_joint_control import purchases as candidate


RULES = ('search_probe','protected','no_weight','paired')
ACCOUNTS = ('fixed','upfront','scheduled','on_demand')


def deposit(account, step, cash, left):
    if account == 'upfront' and step == 0:
        return left
    if account == 'scheduled' and step:
        return FEE // 2
    if account == 'on_demand':
        return min(left, max(0, FEE-cash))
    return 0


def shuffled_stream(name):
    _, draw, index = name.split('_')
    source = pd.read_csv(DATA / 'all_new.csv')
    rng = np.random.default_rng(237441 + int(draw))
    ids = np.array_split(rng.permutation(len(source)), 12)[int(index)]
    return source.iloc[ids]


@lru_cache(None)
def information(name, base, with_search=True):
    if name.startswith('shuffle'):
        meta = shuffled_stream(name)
        law = forecast(meta[['ne','no']].to_numpy(), GOAL)
    else:
        meta, law = prepare(name)
    batches = []
    for i, ids in enumerate(np.array_split(np.arange(len(meta)),3)):
        features = meta.iloc[ids][['ne','no']].to_numpy()
        local = law.subset(ids)
        nominal = plan(local, base, 38000+i+base) if with_search else None
        batches.append((features, features[:,1]*2, local, base, nominal))
    return meta.molecule.to_numpy(), batches


def metered(samples, features, widths, law, base, nominal):
    fixed = sum(s.new(base) >= GOAL for s in samples)

    @lru_cache(None)
    def operate(method, balance, future, fee, reserve):
        def controller(context, allocation, cash, remaining):
            policy = purchases if method in RULES else candidate
            return policy(law, allocation, cash, remaining, method, fee, reserve, nominal)

        count, jobs, after, spent, ms = serve(samples, features, base, balance, future,
                                              method, 0, controller=controller)
        assert after == balance + len(samples)*base*UNIT + fee - spent
        assert count >= fixed
        return dict(filled=count, fixed=fixed, jobs=jobs, after=after,
                    spent=spent/1e6, compute_ms=ms)
    return operate


def replay(job):
    name, rep, base, study = job
    molecules, batches = information(name, base)
    operators = []
    for ids, args in zip(np.array_split(molecules,3), batches):
        samples = [Sequence(int(k), 156881+100*int(k)+rep) for k in ids]
        if study == 'accounts':
            operator, _ = audit(samples, *args)
        else:
            operator = metered(samples, *args)
        operators.append(operator)
    methods = {'accounts': RULES,
               'continuation': ('instant','continuation','joint','joint_future'),
               'components': ('joint_no_risk','joint_myopic','joint_future'),
               'regroup': RULES+('joint_no_risk','joint_myopic','joint_future'),
               'transfer': RULES+('joint_future','joint_recourse','joint_recourse_one',
                                  'joint_recourse_now','joint_recourse_zero')}[study]
    accounts = ACCOUNTS if study=='accounts' else ('fixed',)
    rows = []
    for order in permutations(range(3)):
        for method in methods:
            for account in accounts:
                cash = FEE
                left = 0 if account == 'fixed' else FEE
                for step, i in enumerate(order):
                    draw = deposit(account,step,cash,left)
                    left -= draw
                    cash += draw
                    assert left >= 0
                    h = 2-step
                    outcome = operators[i](method, cash, h, FEE, h*FEE)
                    result = outcome[0] if study == 'accounts' else outcome
                    rows.append(dict(volume=name,base=base,rep=rep,arrival='-'.join(map(str, order)),
                                     step=step,method=method,account=account,draw=draw/1e6,
                                     lost=cash<FEE,balance=cash,**result))
                    cash = result['after']
    return rows


def main(args):
    names = ['extension'+str(i) for i in range(12)]
    reps = range(12)
    if args.stage == 'pilot':
        names, reps = ['prospective','finalcheck'], [0]
    if args.stage == 'streams':
        reps = [0]
    tasks = [(name,r,base,args.study) for name in names for base in BASES for r in reps]
    stream_count = len(names)
    if args.study in ('regroup','transfer'):
        stream_count = 1 if args.stage=='pilot' else 12
        start = 12 if args.study=='transfer' else 0
        tasks = [(f'shuffle_{r}_{i}',r+12,base,args.study) for r in range(start,start+len(reps))
                 for i in range(stream_count) for base in (100000,150000,250000)]
    rows = []
    with ProcessPoolExecutor(min(len(tasks),args.workers)) as pool:
        for i, chunk in enumerate(pool.map(replay,tasks),1):
            rows.extend(chunk)
            if i%24==0:
                print(args.study,i,len(tasks),flush=True)
    table = pd.DataFrame(rows)
    keys = ['base','method','account','volume','rep','arrival']
    paths = table.groupby(keys).agg(filled=('filled','sum'),lost=('lost','max'),
                                    spent=('spent','sum'),jobs=('jobs','sum'),draw=('draw','sum'))
    assert paths.draw.max() <= 2
    totals = paths.groupby(level=keys[:3]).mean()*stream_count
    totals['lost'] = paths.lost.groupby(level=keys[:3]).sum()
    print(totals.round(4).to_string())
    if args.stage=='full':
        write(table,args.study)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('stage',choices=['pilot','streams','full'])
    cli.add_argument('study',choices=['accounts','continuation','components','regroup','transfer'])
    cli.add_argument('--workers',type=int,default=min(6,max(1,(os.cpu_count() or 2)//2)))
    main(cli.parse_args())
