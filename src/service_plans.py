"""Plan two inspections under a worst-case shortfall cost for the next grants."""
from itertools import product

import numpy as np
from numba import njit
from scipy.optimize import linprog


@njit
def two_orders(grid,prob,base,need,weight):
    # Each pair creates two nested returns. The last part has higher
    # probability, hence receives a claim on the reserve first.
    n,width = grid.shape
    value = np.zeros(need+1)
    choice = np.zeros((n,need+1,3),np.int64)
    for i in range(n):
        local = np.full(need+1,-1.)
        first = np.empty(need+1,np.int64)
        second = np.empty(need+1,np.int64)
        for u in range(width):
            if u+1<width and grid[i,u+1]==grid[i,u]:
                continue
            d = grid[i,u]
            for v in range(u,width):
                if v+1<width and grid[i,v+1]==grid[i,v]:
                    continue
                e = grid[i,v]
                early,late = prob[i,u],prob[i,v]
                mean = (e-d)*early+(base-e)*late
                for claim in range(min(need,base-d)+1):
                    shared = min(claim,base-e)
                    insured = shared*late+(claim-shared)*early
                    score = mean+weight*insured
                    if score>local[claim]:
                        local[claim] = score
                        first[claim] = d
                        second[claim] = e
        new = np.full(need+1,-1.)
        for claim in range(need+1):
            if local[claim]<0:
                break
            for available in range(claim,need+1):
                score = value[available-claim]+local[claim]
                if score>new[available]:
                    new[available] = score
                    choice[i,available,0] = available-claim
                    choice[i,available,1] = first[claim]
                    choice[i,available,2] = second[claim]
        value = new
    orders = np.empty((n,2),np.int64)
    state = need
    for i in range(n-1,-1,-1):
        orders[i] = choice[i,state,1:]
        state = choice[i,state,0]
    return orders,value[need]


def check(count):
    rng = np.random.default_rng(46251)
    gap = 0.
    for _ in range(count):
        # Each request has three possible hitting times. Optimize the joint
        # mass directly for each pair of orders, independently of the recursion.
        n = 2
        price = float(rng.uniform(0.,4.))
        base = 12
        need = int(rng.integers(0,19))
        grid = np.sort(rng.choice(np.arange(1,base),4,replace=False).reshape(n,2),axis=1)
        mass = rng.dirichlet(np.ones(3),n)
        prob = np.cumsum(mass,axis=1)[:,:2].copy()
        orders,value = two_orders(grid,prob,base,need,price)
        hits = np.column_stack((grid,[base+1]*n))
        options = list(product(range(3),repeat=n))
        outcomes = np.array([hits[np.arange(n),ix] for ix in options])
        system = np.identity(3)[np.array(options)].reshape(9,6).T
        best = -1.
        for pair in product([(0,0),(0,1),(1,1)],repeat=2):
            plan = np.take_along_axis(grid,np.array(pair),axis=1)
            d,e = plan.T
            released = ((e-d)*(outcomes<=d)+(base-e)*(outcomes<=e)).sum(1)
            result = linprog(released+price*np.minimum(need,released),A_eq=system,b_eq=mass.ravel())
            assert result.success
            best = max(best,result.fun)
            if np.array_equal(orders,plan):
                gap = max(gap,abs(value-result.fun))
        gap = max(gap,abs(best-value))
        assert gap<1.e-8
    print('Two inspections, joint-law check',count,'maximum error',gap)


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['pilot','full'])
    check(4 if parser.parse_args().stage=='pilot' else 512)
