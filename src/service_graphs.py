"""Test a prefix service on ordered optimization and precision requests."""
import argparse
from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd

from service_control import settle
from service_reserve import inspect
from service_endpoints import OUTPUT, BOUND, PSI, RATE, ERROR

KEY = ['family','qubits','layer']
STEP = 32
DEST = Path(__file__).resolve().parents[1]/'results'/'service'


def independent(orders,probs,base,fee):
    # Submissions without outstanding obligations need no mandatory launch.
    # Dominance in release and probability of avoiding the fee is preserved
    # by all continuations. Keep the entire efficient set after each row.
    gain,settled = np.zeros(1),np.ones(1)
    chosen = np.empty((1,0),int)
    for grid,p in zip(orders,probs):
        new_gain = (gain[:,None]+(base-grid)*p).ravel()
        prob = (settled[:,None]*np.where(grid==base,1.,p)).ravel()
        idx = np.lexsort((-new_gain,-prob))
        keep = idx[np.r_[True,np.diff(np.maximum.accumulate(new_gain[idx]))>1e-10]]
        previous,col = np.divmod(keep,len(p))
        chosen = np.column_stack((chosen[previous],grid[col]))
        gain,settled = new_gain[keep],prob[keep]
    return chosen[np.argmax(gain-fee*(1-settled))]


def quote(training,base,fee,cash,future,method):
    if method=='fixed' or cash<fee:
        return np.full(len(training),base)
    rounded = np.minimum((training+STEP-1)//STEP*STEP,base)
    grid = np.column_stack((rounded,np.full(len(training),base)))
    prob = np.mean(training[:,:,None]<=grid[:,None,:],axis=1)
    if method=='independent':
        return independent(grid,prob,base,fee)
    if method=='half':
        return np.full(len(training),base//2)
    order,_,value = inspect(grid,prob,base,STEP,fee,cash,future,weight=1.)
    if value <= 0:
        return np.full(len(training),base)
    return order


@lru_cache(None)
def errors():
    return np.load(OUTPUT.with_suffix('.npy'),mmap_mode='r',allow_pickle=False)


def forecast(records,base,task,training,opening):
    grid = np.arange(base,2*base+1,STEP)
    if task=='precision':
        # Forecast a crossing with five percent time slack for sampling noise.
        # Read just the running loss available at the paid checkpoint.
        v = errors()[records.run.to_numpy(),opening//STEP-1]/opening
        drift = RATE*ERROR-PSI*v
        expected = BOUND/np.maximum(1e-15,drift)
        planned = np.where(expected<=2*base,np.minimum(2*base,1.05*expected),np.inf)
        return (grid[None,:]>=planned[:,None]).astype(float)
    out = np.zeros((len(training),len(grid)))
    for j,row in enumerate(training):
        survivors = row[row>opening[j]]
        if len(survivors):
            out[j] = np.mean(survivors[:,None]<=grid[None,:],axis=0)
    return out


def execute(records,training,base,fee,cash,future,method,task):
    opening = quote(training,base,fee,cash,future,method)
    hit = records[task].to_numpy()
    start = cash + len(records)*base+fee
    assert start-opening.sum()-fee >= (base-opening).sum()+fee*(opening<base).any()
    active = hit>opening
    final = np.where(active,base,opening)
    budget = start-final.sum()-2*fee-future*fee
    if active.any() and budget>=STEP and method!='fixed':
        prediction = forecast(records.loc[active],base,task,training[active],opening[active])
        final[active] += STEP*settle(prediction,int(budget)//STEP,future)
    calls = 1 + int((final>opening).any())
    cost = int(final.sum()+calls*fee)
    assert cost<=start and (final<=2*base).all() and ((hit<=final)|(final>=base)).all()
    assert (np.minimum(hit,final)>=np.minimum(hit,base)).all()
    return dict(n=len(hit),fixed=sum(hit<=base),cap=sum(hit<=2*base),filled=sum(hit<=final),
                shots=final.sum(),jobs=calls,cost=cost,ending=start-cost)


def run(pilot):
    all_rows = pd.read_csv(OUTPUT)
    bank = all_rows[all_rows.instance<5]
    assert len(bank)==925 and len(all_rows)==1850
    assert not all_rows.duplicated(KEY+['instance']).any()
    results = []
    for task in ('optimum','precision'):
        prior = bank.pivot(index=KEY,columns='instance',values=task)
        assert prior.shape==(185,5) and prior.notna().all().all()
        for index in ([5] if pilot else range(5,10)):
            group = all_rows[all_rows.instance==index].sample(frac=1,random_state=62020+index)
            assert len(group)==185
            groups = np.array_split(np.arange(len(group)),19)
            for base in (8192,16384,24576):
                for fee in ([base//4] if pilot else [base//8,base//4,base//2]):
                    for method in ('fixed','half','independent','protected'):
                        cash = fee
                        for i,subset in enumerate(groups):
                            records = group.iloc[subset]
                            training = prior.loc[pd.MultiIndex.from_frame(records[KEY])].to_numpy()
                            row = execute(records,training,base,fee,cash,int(i<len(groups)-1),method,task)
                            results.append(dict(task=task,instance=index,base=base,batch=i,fee=fee,
                                                method=method,balance=cash,**row))
                            cash = row['ending']
    result = pd.DataFrame(results)
    result['saving'] = result.n*result.base+result.fee-result.cost
    print(result[result.fee*4==result.base].groupby(['task','base','method'])[
        ['n','fixed','filled','cap','jobs','saving']].sum().to_string())
    if not pilot:
        DEST.mkdir(parents=True,exist_ok=True)
        result.to_csv(DEST/'graphs.part',index=False)
        (DEST/'graphs.part').replace(DEST/'graphs.csv')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('stage',choices=['pilot','full'])
    run(cli.parse_args().stage=='pilot')
