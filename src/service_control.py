"""Paid observations with a protected balance for the remaining stream."""
from functools import lru_cache

import numpy as np

from quota_budget import allocate, curves
from quota_refund import maximize
from quota_sufficient import least_work
from service_reserve import inspect
from service_plans import two_orders

UNIT = 350
FEE = 2_000_000
TICK = 100
GOAL = 2000


def menu(law, base, lower):
    n = len(law.times)
    grid = np.column_stack((np.full(n,lower),law.times.clip(lower,base),np.full(n,base)))
    p = np.column_stack((((law.times<=lower)*law.weights).sum(1),law.weights.cumsum(1),np.ones(n)))
    return grid,p.clip(0.,1.)


@lru_cache(2048)
def predictive(paid, seen, single, base):
    assert seen < GOAL and paid%TICK == 0
    cdf = curves(np.array([single+.5]),np.array([paid-single+.5]),
                 np.array([GOAL-seen]),np.array([2*base-paid]))
    return cdf[0,::TICK].copy()


def posteriors(paid, seen, single, base):
    live = np.flatnonzero(seen < GOAL)
    offsets = (base-paid[live])//TICK
    forecasts = np.empty((len(live),1+base//TICK))
    inspection = np.empty_like(forecasts)
    grid = np.empty_like(forecasts,dtype=int)
    for lane,i in enumerate(live):
        law = predictive(int(paid[i]),int(seen[i]),int(single[i]),base)
        forecasts[lane] = law[offsets[lane]:]
        steps = np.minimum(offsets[lane], np.arange(inspection.shape[1]))
        inspection[lane] = law[steps]
        grid[lane] = paid[i]+TICK*steps
    return live,forecasts,inspection,grid


def settle(forecasts, units, future):
    n = len(forecasts)
    lo = np.zeros(n,int)
    if not n or not units:
        return lo
    hi = lo + forecasts.shape[1]-1
    economic,_ = least_work(forecasts,lo,hi,.05/(n*(future+1)))
    if economic.sum() <= units:
        extra = economic
    else:
        extra,_ = allocate(forecasts,lo,hi,units)
    gain = (forecasts[np.arange(n),extra]-forecasts[:,0]).sum()
    return lo if future and gain<=.05 else extra


def purchases(law, base, balance, future, method='protected', fee=FEE, reserve=None, nominal=None):
    """Yield increments. Send back two paid counts for each request at each inspection."""
    full = np.full(len(law.times), base, int)
    if method == 'fixed' or balance < fee:
        yield full
        return
    if reserve is None:
        reserve = future*fee
    grid,p = menu(law,base,min(50000,base//2))
    guarded = False
    if method in ('search','search_probe'):
        first, gross, value = nominal
        first = first.copy()
        if method=='search_probe' and balance>=2*fee and gross>=2*fee:
            first = np.minimum(first,base//(4*TICK)*TICK)
    else:
        unit = UNIT*TICK
        weight = base*UNIT/fee if method!='no_weight' else 0.
        if method=='paired':
            weight /= len(full)
        horizon = min(future,1) if method=='myopic' else future
        single,gross,value = inspect(grid*UNIT,p,base*UNIT,unit,fee,balance,horizon,weight)
        first = single//UNIT
        first = np.where(((base-grid)*p).max(1)>0,first,base)
        if value<=0.:
            ordinary,net,_ = maximize(grid,p,base,UNIT,fee)
            if net>0.:
                first,value = ordinary,net
        if horizon and balance<2*fee and method!='no_guard' and value>=fee:
            witness = np.array([np.searchsorted(row,5/6-1e-10) for row in p])
            quantiles = grid[np.arange(len(p)),witness]
            lane = quantiles.argmin()
            if (base-quantiles[lane])*UNIT>=fee:
                first[lane] = max(first[lane],quantiles[lane])
                guarded = True
        if balance>=2*fee and method!='no_screen':
            if method=='paired':
                wanted = max(0,(2+horizon)*fee-balance+unit-1)//unit
                orders,score = two_orders(grid//TICK,p,base//TICK,wanted,weight)
                net = score*unit-2*fee-weight*min(2*fee,wanted*unit)
                if net>value:
                    value = net
                    first = np.where(orders[:,0]<orders[:,1],orders[:,0]*TICK,first)
                    first = np.minimum(first,base//(4*TICK)*TICK)
            elif gross>fee:
                first = np.minimum(first,base//(4*TICK)*TICK)
                value = gross-fee
    if value<=1.e-8:
        if balance<=reserve+fee:
            yield full
            return
        if method!='search':
            first = np.full(len(full),min(50000,base//2),int)
    paid = first.copy()
    seen,single = yield paid.copy()
    waves = 1
    live,final,inspection,grid = posteriors(paid,seen,single,base)
    released = int((base-paid[seen>=GOAL]).sum())*UNIT
    room = released if method=='search' else balance+released-fee-int(guarded)*fee
    if len(live) and room>=fee and method!='single':
        order,benefit,_ = maximize(grid,inspection,base,UNIT,fee)
        if benefit>1.e-7 and (order>paid[live]).any():
            increment = np.zeros_like(paid)
            increment[live] = order-paid[live]
            paid += increment
            seen,single = yield increment
            live,final,_,_ = posteriors(paid,seen,single,base)
            waves += 1
    floor = np.where(seen>=GOAL,paid,base)
    change = (base-floor).sum()*UNIT
    funds = balance+change-waves*fee
    if not len(live):
        return
    assert funds>=0
    if method not in ('search','search_probe','rigid','drain') and future:
        unit = TICK*UNIT
        low = max(0,int(funds)-reserve)//unit
        high = max(0,int(funds)-fee)//unit
        safe = settle(final,low,future)
        liberal = settle(final,high,future)
        lanes = np.arange(len(live))
        if (final[lanes,liberal]-final[lanes,safe]).sum()>.5:
            reserve = fee
    units = max(0,int(funds)-reserve)//(TICK*UNIT)
    floor[live] += TICK*settle(final,units,future)
    if (floor>paid).any():
        yield floor-paid
