"""Isolate using one dependence law for the fee and the reserve shortfall."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import permutations, product
import os

import numpy as np
import pandas as pd

from quota_distinct import Sequence
from quota_online_replay import serve
from service_account_report import DATA, check, compare
from service_accounts import information
from service_control import FEE, UNIT, GOAL, menu
from service_joint import optimize, price, separate
from service_joint_check import direct
from service_joint_control import first_order, order_menu, purchases
from service_trials import BASES, write


def verify(cases):
    rng = np.random.default_rng(197686)
    gap = 0.
    for _ in range(cases):
        n = rng.integers(1,5)
        fee = float(rng.integers(1,6))
        penalty = rng.integers(1,25)/2
        cushion = float(rng.integers(-4,5))
        options = []
        for i in range(n):
            releases = np.sort(rng.integers(1,12,2))
            failure = np.sort(rng.integers(0,11,2))/10
            options.append([(0.,0.), *zip(releases,failure)])
        selection, value = separate(options,fee,penalty,cushion)
        best = -np.inf
        for indices in product(range(3),repeat=n):
            choices = [row[j] for row,j in zip(options,indices)]
            current = direct(choices,fee,[(1.,0.)])
            current += direct(choices,fee,[(0.,0.),(penalty,penalty*cushion)])
            best = max(best,current)
            if np.array_equal(selection,indices):
                gap = max(gap,abs(value-current))
        gap = max(gap,abs(value-best))
    assert gap < 1e-6
    print('Separate extremes verified',cases,'maximum error',gap,flush=True)


def paired_openings(law, base, balance, future):
    weight = base*UNIT/FEE
    if balance < FEE or balance >= (future+1)*FEE:
        opening = first_order(law,base,balance,future,FEE,weight) if balance>=FEE else None
        return opening, opening, 0., 0.
    options, indices = order_menu(*menu(law, base, min(50000,base//2)),base)
    fee = FEE/1e6
    cushion = (balance-future*FEE)/1e6
    baseline = min(0.,weight*cushion)
    joint, best, _ = optimize(options,fee,price(weight,cushion))
    chosen = [row[j] for row,j in zip(options,joint)]
    release, miss = np.array(chosen).T
    width = fee*(min(1.,miss.sum())-miss.max())
    # If the separate bound is tight at the joint optimum it also certifies
    # optimality for the separate problem. Resolve ties using this same order.
    at_joint = best
    if width > 1e-9:
        adverse = [(0.,0.),(weight,weight*cushion)]
        _, risk, _ = optimize([[entry] for entry in chosen],fee,adverse)
        at_joint = release @ (1-miss) - fee*min(1.,miss.sum()) + risk
    assert -1e-6 <= best-at_joint <= width+1e-6
    other, score = joint, at_joint
    if best-at_joint > 1e-7:
        other, score = separate(options,fee,weight,cushion)
        assert at_joint-1e-6 <= score <= best+1e-6
        if score-at_joint <= 1e-7:
            other = joint

    def order(choice, value):
        shots = np.array([row[j] for row,j in zip(indices,choice)])
        return shots, 1e6*(value-baseline)

    return order(joint,best), order(other,score), best-at_joint, score-at_joint


def run(task):
    name, base, replicates, study = task
    molecules, batches = information(name, base, with_search=False)
    methods = ('joint_future','separate')
    if study == 'settlement':
        methods = ('joint_future','joint_one_fee','joint_all_fees','joint_fee_only','joint_no_jump')
    if study == 'recourse':
        methods = ('joint_future','joint_recourse','joint_recourse_one','joint_recourse_now','joint_recourse_zero')

    @lru_cache(None)
    def openings(index,balance,future):
        law = batches[index][2]
        if study != 'dependence':
            value = None
            neutral = None
            if balance >= FEE:
                value = first_order(law, base, balance, future, FEE, base*UNIT/FEE)
                if study == 'recourse':
                    neutral = first_order(law, base, balance, future, FEE, 0.)
            return value, neutral, 0., 0.
        return paired_openings(law,base,balance,future)

    rows = []
    for rep in replicates:
        samples = [[Sequence(int(k),156881+100*int(k)+rep) for k in block]
                   for block in np.array_split(molecules,3)]
        fixed = [sum(s.new(base)>=GOAL for s in block) for block in samples]

        @lru_cache(None)
        def issue(index,balance,future,mode):
            features, _, law, _, _ = batches[index]
            joint, other, spread, advantage = openings(index,balance,future)
            opening = other if mode in ('separate','joint_recourse_zero') else joint
            rule = 'joint_future' if mode=='separate' else mode
            def controller(context,allocation,cash,remaining):
                return purchases(law,allocation,cash,remaining,rule,FEE,opening=opening)
            full, jobs, left, spent, _ = serve(samples[index],features,base,balance,future,
                                               mode,0,controller=controller)
            return dict(filled=full, jobs=jobs, after=left, spent=spent/1e6, fixed=fixed[index],
                        bound_gap=spread, order_loss=advantage)

        for sequence in permutations(range(3)):
            for mode in methods:
                cash = FEE
                for step,index in enumerate(sequence):
                    outcome = issue(index,cash,2-step,mode)
                    rows.append(dict(volume=name,base=base,rep=rep,arrival='-'.join(map(str,sequence)),
                                     step=step,method=mode,account='fixed',draw=0.,lost=cash<FEE,
                                     balance=cash,**outcome))
                    cash = outcome['after']
    return rows


def main(stage,workers,study):
    pilot = stage=='pilot'
    if study == 'dependence':
        verify(8 if pilot else 512)
    tasks = [('extension'+str(i),b,range(12)) for b in BASES for i in range(12)]
    tasks += [(f'shuffle_{r}_{i}',b,[r+12]) for b in (100000,150000,250000)
              for r in range(12) for i in range(12)]
    if pilot:
        tasks = [('extension0',100000,[0]),('extension5',100000,[0]),('shuffle_0_0',250000,[12]),
                 ('shuffle_0_1',100000,[12]),('shuffle_0_7',100000,[12]),('shuffle_0_9',100000,[12])]
    rows = []
    with ProcessPoolExecutor(max_workers=min(workers,len(tasks))) as pool:
        for i,records in enumerate(pool.map(run,[(*job,study) for job in tasks]),1):
            rows.extend(records)
            if i%48==0:
                print(i,len(tasks),flush=True)
    result = pd.DataFrame(rows)
    for source, prefix in [('components','extension'),('regroup','shuffle')]:
        frame = result[result.volume.str.startswith(prefix)]
        paired = frame[frame.method.eq('joint_future')]
        compare(paired,pd.read_csv(DATA/(source+'.csv')))
        if not pilot:
            check(frame)
        print(source,study,flush=True)
        if study == 'dependence':
            print(paired.groupby('base')[['bound_gap','order_loss']].agg(['max',lambda x:(x>1e-7).sum()]).to_string())
        print(frame.groupby(['base','method'])[['filled','jobs','spent']].sum()/(1 if pilot else 72))
    if not pilot:
        if study != 'dependence':
            result = result.drop(columns=['bound_gap','order_loss'])
        write(result,study)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('stage',choices=['pilot','full'])
    cli.add_argument('--study',choices=['dependence','settlement','recourse'],default='dependence')
    cli.add_argument('--workers',type=int,default=min(6,max(1,(os.cpu_count() or 2)//2)))
    args = cli.parse_args()
    main(args.stage,args.workers,args.study)
