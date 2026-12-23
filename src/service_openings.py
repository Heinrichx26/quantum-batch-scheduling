"""Compare both optimizer transfers before any simulated measurements arrive."""
import argparse

import numpy as np
import pandas as pd

from quota_nominal import solve
from service_trials import prepare, write


def check(pilot):
    rows = []
    for j in range(1 if pilot else 12):
        name = 'extension' + str(j)
        meta, law = prepare(name)
        for i, ids in enumerate(np.array_split(np.arange(len(meta)), 3)):
            for base in [100000, 250000]:
                exact, exchange = solve(law.subset(ids), base, 38000+i+base)
                assert exact['method'] == 'CABS' and exchange['method'] == 'ISA'
                assert exact['loss_s'] < 1e-7
                rows.append(dict(volume=name,batch=i,base=base,exact=exact['net_s'],
                                 annealed=exchange['net_s'],loss_s=exchange['loss_s'],
                                 identical=np.array_equal(exact['first'], exchange['first'])))
    summary = pd.DataFrame(rows)
    print(summary.groupby('base').agg({'loss_s':['max','mean'], 'identical':['sum','size']}))
    if not pilot:
        write(summary,'openings')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['pilot','full'])
    check(parser.parse_args().stage=='pilot')
