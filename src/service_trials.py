"""Matched streams with a logged order, fee liability and customer ledger."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import permutations
import os
from pathlib import Path

import numpy as np
import pandas as pd

from quota_distinct import Sequence, DATA
from quota_nominal import solve
from quota_online import schedule
from quota_recourse import forecast
from quota_class_transfer import catalogue, neighbours
from service_control import FEE, UNIT, GOAL, purchases

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT/'results'/'service'
METHODS = ['fixed','search','search_probe','previous','protected','myopic','no_screen',
           'no_guard','no_weight','rigid','paired','single']
BASES = (100000,250000)


def write(frame, name):
    OUTPUT.mkdir(exist_ok=True,parents=True)
    file = OUTPUT/(name+'.csv')
    frame.to_csv(file.with_suffix('.part'),index=False)
    file.with_suffix('.part').replace(file)


def prepare(name):
    if name.startswith('extension'):
        meta = pd.read_csv(DATA/'all_new.csv')
        original = catalogue()
        assert set(meta.molecule).isdisjoint(original.molecule) and meta.molecule.is_unique
        frame = meta.iloc[np.array_split(np.arange(len(meta)),12)[int(name[9:])]]
    elif name.startswith('class'):
        meta = catalogue()
        label = sorted(meta.category.unique())[int(name[5:])]
        frame = meta[meta.category==label]
        mask = meta.category.iloc[:245].to_numpy()!=label
        return frame, neighbours(frame[['ne','no']].to_numpy(),mask)
    else:
        frame = pd.read_csv(DATA/(name+'.csv'))
    return frame,forecast(frame[['ne','no']].to_numpy(),GOAL)


def plan(law,base,seed):
    records = solve(law,base,seed)
    assert len(records)==2
    exact = next(r for r in records if r['method']=='CABS')
    assert exact['loss_s'] < 1.e-7
    first = exact['first']
    p = (law.weights*(law.times<=first[:,None])).sum(1)
    return first, float((base-first)@p)*UNIT, exact['net_s']*1.e6


def audit(block,features,widths,law,base,nominal):
    fixed = np.array([s.delivered(base).size for s in block])
    hit = np.array([s.first[GOAL-1] if len(s.first)>=GOAL else 1500001 for s in block])

    @lru_cache(None)
    def reply(orders):
        seen = np.array([s.new(w) for s,w in zip(block,orders)])
        single = np.array([np.sum(s.counts(w)==1) for s,w in zip(block,orders)])
        return seen,single

    @lru_cache(None)
    def operate(method,balance,future,fee,reserve):
        if method=='previous':
            assert fee==FEE
            agent = schedule(features,base,balance,future)
        else:
            agent = purchases(law,base,balance,future,method,fee,reserve,nominal)
        paid = np.zeros(len(block),int)
        start = balance+len(block)*base*UNIT+fee
        cash = start
        legs = []
        delta = next(agent)
        while True:
            assert (delta>=0).all() and 0<delta.sum()<10_000_000 and delta@widths<=4_700_000_000
            paid += delta
            assert (paid <= 2*base).all()
            legs.append(int(delta.sum()))
            cash -= int(delta.sum())*UNIT+fee
            # Worst required repair before the new response arrives.
            repair = np.maximum(0,base-paid)
            if len(legs)>1:
                repair[seen>=GOAL] = 0
            assert cash >= int(repair.sum())*UNIT+fee*int(repair.any())
            seen,single = reply(tuple(paid))
            try:
                delta = agent.send((seen,single))
            except StopIteration:
                break
        assert len(legs)<=3 and cash>=0 and ((paid>=base)|(seen>=GOAL)).all()
        after = np.minimum(seen,GOAL)
        assert (after>=fixed).all() and (after==GOAL).sum()==(paid>=hit).sum()
        for s,w in zip(block,paid):
            before = s.delivered(base)
            assert np.array_equal(s.delivered(w)[:len(before)],before)
        return dict(filled=int(sum(after==GOAL)),fixed=int(sum(fixed==GOAL)),
                    ceiling=int(sum(hit<=2*base)),gain=int((after-fixed).sum()),
                    jobs=len(legs),spent=(start-cash)/1.e6,after=cash), paid, fixed, after
    return operate,hit


def run(work):
    name,rep,base,stage,methods = work
    frame,law = prepare(name)
    blocks = np.array_split(np.arange(len(frame)),3)
    samples = [Sequence(int(m),156881+100*int(m)+rep) for m in frame.molecule]
    ops,limits = [],[]
    for i,ids in enumerate(blocks):
        block = [samples[j] for j in ids]
        context = frame.iloc[ids][['ne','no']].to_numpy()
        local = law.subset(ids)
        nominal = plan(local,base,38000+i+base) if 'search' in methods or 'search_probe' in methods else None
        operation,hit = audit(block,context,context[:,1]*2,local,base,nominal)
        ops.append(operation)
        limits.append((np.sort(hit[(hit>base)&(hit<=2*base)]-base)*UNIT,
                       np.maximum(base-hit,0).sum()*UNIT))
    records,ledger = [],[]
    for order in permutations(range(3)):
        arrival = '-'.join(map(str,order))
        for method in methods:
            fee = {'split2':2*FEE,'split3':3*FEE}.get(method,FEE)
            cash = FEE if method=='unfunded' else fee
            if method=='unfunded':
                fee = 2*FEE
            for step,i in enumerate(order):
                remaining = 2-step
                future = 1 if method=='rolling' else remaining
                if method=='grant' and step:
                    cash += fee//2
                reserve = 0 if method=='drain' else future*fee
                metrics,paid,before,after = ops[i](method,cash,future,fee,reserve)
                info = dict(volume=name,base=base,rep=rep,arrival=arrival,batch=i,step=step,method=method)
                records.append(dict(**info,**metrics,fee=fee,balance=cash,n=len(paid)))
                cash = metrics['after']
                if stage=='confirm' and method in ('protected','search','search_probe'):
                    for j,w,old,new in zip(blocks[i],paid,before,after):
                        ledger.append(dict(**info,molecule=samples[j].molecule,paid=w,before=old,after=new))
        if 'fixed' in methods:
            # Maximum outgoing balance for each additional completion count.
            frontier = {0:FEE}
            for i in order:
                costs,release = limits[i]
                updated = {}
                for count,cash in frontier.items():
                    for k,cost in enumerate(np.r_[0,costs.cumsum()]):
                        left = cash-cost
                        if cash>=FEE:
                            left = max(left,cash+release-FEE-cost)
                        if cash>=FEE+cost:
                            left = max(left,cash+release-cost)
                        if left>=0:
                            updated[count+k] = max(updated.get(count+k,-1),left)
                frontier = updated
            for row in records[-3*len(methods):]:
                row['upper_gain'] = max(frontier)
    return records,ledger


def main(stage,workers):
    names = ['prospective','finalcheck']
    reps = range(12)
    methods = METHODS
    if stage=='pilot':
        reps = range(1)
        names = names[:1]
    elif stage=='classes':
        names = ['class'+str(i) for i in range(16)]
        methods = ['fixed','search','search_probe','protected','paired','single']
    elif stage in ('confirm','sensitivity','original'):
        names = ['trial11','trial12','trial13']
        if stage!='original':
            names += ['extension'+str(i) for i in range(12)]
    if stage=='sensitivity':
        methods = ['rolling','split2','split3','grant','drain','unfunded']
    jobs = [(name,r,b,stage,methods) for name in names for r in reps for b in BASES]
    data,ledger = [],[]
    with ProcessPoolExecutor(min(len(jobs),workers)) as pool:
        for k,(rows,customers) in enumerate(pool.map(run,jobs),1):
            data.extend(rows)
            ledger.extend(customers)
            if k%24==0:
                print(stage,k,len(jobs),flush=True)
    table = pd.DataFrame(data)
    summary = table.groupby(['base','method','volume','rep','arrival'])[['fixed','filled','ceiling','jobs','spent']].sum()
    print(summary.groupby(level=[0,1,2]).mean().groupby(level=[0,1]).sum().round(3).to_string())
    if stage!='pilot':
        write(table,stage)
        if ledger:
            write(pd.DataFrame(ledger),stage+'_customers')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['pilot','development','classes','confirm','sensitivity','original'])
    parser.add_argument('--workers',type=int,default=min(6,max(1,(os.cpu_count() or 2)//2)))
    args = parser.parse_args()
    main(args.stage,args.workers)
