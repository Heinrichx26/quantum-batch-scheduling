"""Verify joint pricing independently by enumerating menus and optimizing outcome masses."""
import argparse
from itertools import product

import numpy as np
from scipy.optimize import linprog

from service_joint import optimize, price


def direct(options, fee, slopes):
    r, q = np.array(options).T
    fail = np.array(list(product([0.,1.],repeat=len(options))))
    net = (1-fail) @ r - fee*fail.any(axis=1)
    costs = np.minimum.reduce([s*net+d for s,d in slopes])
    result = linprog(costs, A_eq=np.vstack([np.ones(len(net)),fail.T]), b_eq=np.r_[1.,q])
    assert result.success
    return result.fun


def verify(count):
    rng = np.random.default_rng(742194)
    gap = 0.
    for k in range(count):
        n = rng.integers(1,5)
        fee = rng.integers(1,6)
        options = []
        for i in range(n):
            amounts = np.sort(rng.integers(1,11,size=2))
            q = np.sort(rng.integers(0,11,size=2))/10.
            options.append([(0.,0.), *zip(amounts,q)])
        slopes = price(float(rng.integers(0,18))/2, rng.integers(-4,5))
        if k%2:
            slopes.append((.4, float(rng.integers(0,10))))
        choice, value, _ = optimize(options,fee,slopes)
        selected = [menu[j] for j,menu in zip(choice,options)]
        values = [direct(order,fee,slopes) for order in product(*options)]
        gap = max(gap,abs(value-max(values)),abs(value-direct(selected,fee,slopes)))
        assert gap<1e-6, (k,value,max(values),selected,slopes)
    print('Matched price and decisions',count,'largest error',gap)
    example = [[(0.,0.),(1.25,.5)]]*2
    for rate in [0.,1.,2.]:
        print('Two requests',rate,optimize(example,1.,price(rate))[:2])


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('stage', choices=['pilot','full'])
    verify(8 if cli.parse_args().stage=='pilot' else 512)
