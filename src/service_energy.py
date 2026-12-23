"""Pair projected energies before and after the paid top-up, including partials."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd

from publication_data import service_input
from threadpoolctl import threadpool_limits

from quota_distinct import Sequence
from qiskit_addon_sqd.counts import bitstring_matrix_to_integers
from service_projection import integrals, occupations, project, lowest

RESULTS = Path(__file__).resolve().parents[1]/'results'
SERVICE = RESULTS/'service'


def compute(group):
    m = int(group.molecule.iloc[0])
    ne,h,g,const = integrals(m)
    values = []
    with threadpool_limits(limits=1):
        for rep,orders in group.groupby('rep'):
            seq = Sequence(m,156881+100*m+int(rep))
            dims = sorted(set(orders.before) | set(orders.after))
            strings = seq.bits[seq.order[:max(dims)]]
            bits = occupations(strings)
            width = len(h)
            assert bits.shape[1] == 2*width and (bits.sum(1)==ne).all()
            powers = np.array([1 << j for j in range(width)],dtype=object if width>=64 else int)
            alpha = bitstring_matrix_to_integers(strings[:, width:])
            beta = bitstring_matrix_to_integers(strings[:, :width])
            np.testing.assert_array_equal(bits[:, :width] @ powers, alpha)
            np.testing.assert_array_equal(bits[:, width:] @ powers, beta)
            matrix = project(bits,h,g,const)
            for size in dims:
                sub = matrix[:size,:size]
                off = np.count_nonzero(sub)-np.count_nonzero(sub.diagonal())
                energy = lowest(sub) if size else np.nan
                values.append(dict(molecule=m,rep=rep,dimension=size,energy=energy,coupled=off//2))
    return values


def main(mode):
    if mode=='extended':
        data = pd.read_csv(service_input('confirm_customers.csv'))
        data = data[(data.method=='protected') & data.volume.str.startswith('extension')]
    else:
        data = pd.read_csv(RESULTS/'study'/'quota_delivery_ledger.csv')
        data = data[data.method=='primary']
    pairs = data.loc[data.after>data.before,['base','rep','molecule','before','after']]
    assert pairs.before.min()>0
    groups = [v for _,v in pairs.drop_duplicates().groupby('molecule')]
    if mode=='pilot':
        groups = [v.head(1) for v in groups[:2]]
        pairs = pd.concat(groups)
    with ProcessPoolExecutor(max_workers=min(len(groups),5,os.cpu_count() or 1)) as pool:
        outcomes = pd.DataFrame([row for group in pool.map(compute,groups) for row in group])
    for name in ['before','after']:
        table = outcomes.rename(columns={'dimension':name,'energy':'energy_'+name,'coupled':'coupled_'+name})
        pairs = pairs.merge(table,on=['rep','molecule',name],how='left',validate='many_to_one')
    pairs['decrease'] = pairs.energy_before-pairs.energy_after
    assert pairs.decrease.notna().all() and pairs.decrease.min()>-1.e-8
    pairs['lower'] = pairs.decrease>1.e-8
    pairs['full'] = pairs.after==2000
    print(pairs.groupby(['base','full']).agg({'molecule':['size','nunique'],'lower':'sum',
                       'decrease':['median','max'],'coupled_after':'max'}).to_string())
    if mode!='pilot':
        SERVICE.mkdir(exist_ok=True,parents=True)
        dest = SERVICE/('energy_'+mode+'.csv')
        pairs.groupby(['base','rep','molecule','before','after','energy_before','energy_after',
                       'coupled_before','coupled_after','decrease','lower','full']).size().reset_index(
                       name='occurrences').to_csv(dest.with_suffix('.part'),index=False)
        dest.with_suffix('.part').replace(dest)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode',choices=['pilot','primary','extended'])
    main(parser.parse_args().mode)
