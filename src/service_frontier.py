"""Value of an optional follow-up at the reserve policy's realized output."""
import argparse
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from publication_data import service_input

from quota_distinct import DATA, Sequence
from service_control import FEE, GOAL, UNIT

SERVICE = Path(__file__).resolve().parents[1] / 'results' / 'service'


def prices(times, base, groups):
    """Each row gives k-supplement costs in order, using single-shot prices."""
    releases = []
    costs = []
    for ids in groups:
        local = times[ids]
        releases.append(int(np.maximum(0, base-local).sum()) * UNIT)
        deficits = np.sort(local[(local > base) & (local <= 2*base)] - base)
        costs.append([0] + (UNIT*deficits.cumsum()).tolist())
    return releases, costs


def minimum(releases, costs, order):
    """Backward cost for each delivery target, with zero terminal balance."""
    required = [0]
    for j in reversed(order):
        release = releases[j]
        values = [np.inf] * (len(required) + len(costs[j]) - 1)
        for remaining, credit in enumerate(required):
            for k, cost in enumerate(costs[j]):
                total = cost + credit
                follow = max(FEE, total + FEE - release)
                prepaid = max(FEE + cost, total - release)
                values[k+remaining] = min(values[k+remaining], total, follow, prepaid)
        required = values
    return np.array(required)


def run(pilot):
    meta = pd.read_csv(DATA / 'all_new.csv')
    table = pd.read_csv(service_input('confirm.csv'))
    test = table[(table.method == 'protected') & table.volume.str.startswith('extension')]
    scenarios = test.groupby(['volume', 'rep', 'base', 'arrival']).agg(
        fixed=('fixed','sum'), filled=('filled','sum'), gain=('upper_gain','first'), spent=('spent','sum'))
    records = []
    for j, subset in enumerate(np.array_split(meta.molecule.to_numpy(), 12)):
        name = 'extension' + str(j)
        groups = np.array_split(np.arange(len(subset)), 3)
        for rep in range(1 if pilot else 12):
            times = []
            for key in subset:
                seq = Sequence(int(key), 156881 + 100*int(key) + rep)
                times.append(seq.first[GOAL-1] if len(seq.first) >= GOAL else 1500001)
            times = np.array(times)
            for base in [100000, 250000]:
                release, costs = prices(times, base, groups)
                supplements = np.sort(times[(times > base) & (times <= 2*base)] - base)
                static = np.r_[0, UNIT*supplements.cumsum()]
                fixed = int((times <= base).sum())
                one = fixed + int((static <= FEE).sum()) - 1
                budget = (base*len(times)*UNIT + 4*FEE) / 1e6
                for order in permutations(range(3)):
                    arrival = '-'.join(map(str, order))
                    row = scenarios.loc[name, rep, base, arrival]
                    needed = minimum(release, costs, order)
                    k = int(row.filled) - fixed
                    assert int(row.fixed) == fixed and k >= 0
                    assert len(needed) == len(static) and (np.diff(needed) >= 0).all()
                    assert int((needed <= FEE).sum())-1 == int(row.gain)
                    assert needed[k] <= FEE and row.spent <= budget + 1e-8
                    records.append(dict(volume=name, rep=rep, base=base, arrival=arrival,
                                        fixed=fixed, one=one, filled=int(row.filled),
                                        bound=int(row.gain)+fixed, budget=budget, spent=row.spent,
                                        one_credit=static[k]/1e6, feedback_credit=needed[k]/1e6,
                                        shortfall=max(0, int(static[k])-FEE)/1e6))
        if pilot:
            break
    result = pd.DataFrame(records)
    print(result.groupby('base').mean(numeric_only=True).round(3).to_string())
    if not pilot:
        assert len(result) == 1728
        SERVICE.mkdir(exist_ok=True, parents=True)
        dest = SERVICE / 'frontier.csv'
        result.to_csv(dest.with_suffix('.part'), index=False)
        dest.with_suffix('.part').replace(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['pilot','full'])
    run(parser.parse_args().stage == 'pilot')
