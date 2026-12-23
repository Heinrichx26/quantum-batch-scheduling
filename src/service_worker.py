"""Time the service policies under disjoint, metered responses on the additional streams."""
import argparse
from functools import partial
from itertools import permutations

import numpy as np
import pandas as pd

from quota_distinct import Sequence
from quota_online_replay import serve
from quota_recourse import forecast
from service_control import FEE, GOAL, predictive, purchases
from publication_data import service_input
from service_trials import BASES, prepare, write


def reserve(features, base, balance, remaining):
    return purchases(forecast(features, GOAL), base, balance, remaining)


def joint(features, base, balance, remaining, *, method):
    from service_joint_control import purchases as price_and_settle
    return price_and_settle(forecast(features, GOAL), base, balance, remaining, method, FEE)


def replay(name, rep, pilot, controller):
    frame, _ = prepare(name)
    features = frame[['ne','no']].to_numpy()
    groups = np.array_split(np.arange(len(frame)), 3)
    samples = [Sequence(int(m), 156881 + 100*int(m) + rep) for m in frame.molecule]
    for base in BASES:
        for order in permutations(range(3)):
            cash = FEE
            for step, index in enumerate(order):
                ids = groups[index]
                block = [samples[i] for i in ids]
                predictive.cache_clear()
                full, jobs, left, spent, ms = serve(block, features[ids], base, cash, 2-step,
                                                   'metered', 0, controller=controller)
                yield dict(volume=name, rep=rep, base=base, arrival='-'.join(map(str, order)),
                           step=step, batch=index, balance=cash, filled=full, jobs=jobs,
                           after=left, spent=spent/1e6, compute_ms=ms)
                cash = left
            if pilot:
                break


def main(pilot, method):
    files = {'protected': ('confirm','worker'), 'joint_future': ('components','joint_worker'),
             'joint_recourse': ('recourse','recourse_worker')}
    source, target = files[method]
    controller = reserve if method == 'protected' else partial(joint,method=method)
    if method != 'protected':
        from service_continuation import thresholds
        for base in BASES:
            for h in range(3):
                thresholds(base,h)
    list(replay('prospective', 0, True, controller))
    reference = pd.read_csv(service_input(source+'.csv'))
    reference = reference[reference.method.eq(method)].copy()
    if method != 'protected':
        reference['batch'] = [int(s[2*k]) for s,k in zip(reference.arrival,reference.step)]
    rows = []
    for index in range(1 if pilot else 12):
        name = 'extension' + str(index)
        for rep in range(1 if pilot else 12):
            rows.extend(replay(name, rep, pilot, controller))
    measured = pd.DataFrame(rows)
    keys = ['volume','rep','base','arrival','step']
    actual = measured.drop(columns='compute_ms').set_index(keys)
    assert actual.index.is_unique and len(actual) == (6 if pilot else 5184)
    expected = reference.set_index(keys).loc[actual.index, actual.columns]
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, atol=1e-7, rtol=0)
    print(measured.groupby('base').compute_ms.describe(percentiles=[.5,.95,.99]).round(3).to_string())
    if not pilot:
        write(measured, target)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['pilot', 'full'])
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--joint',dest='method',action='store_const',const='joint_future')
    modes.add_argument('--recourse',dest='method',action='store_const',const='joint_recourse')
    parser.set_defaults(method='protected')
    args = parser.parse_args()
    main(args.stage == 'pilot', args.method)
