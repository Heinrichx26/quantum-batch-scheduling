"""Read archived ledgers and reproduce the molecular and graph comparisons."""
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results' / 'study' / 'service'
if not DATA.exists():
    DATA = ROOT / 'results' / 'service'
PATH = ['volume', 'base', 'rep', 'arrival']


def additional(name):
    frame = pd.read_csv(DATA / (name + '.csv'))
    return frame[frame.volume.str.startswith('extension')].copy()


def delivery():
    for row in pd.read_csv(DATA/'plan.csv').itertuples():
        with (ROOT/'src'/row.file).open('rb') as stream:
            assert file_digest(stream,'sha256').hexdigest() == row.sha256, row.file
    batches = additional('confirm')
    ledger = additional('confirm_customers')
    keys = PATH + ['method','step']
    assert not ledger.duplicated(keys+['molecule']).any()
    assert (ledger.after >= ledger.before).all() and (ledger.paid <= 2*ledger.base).all()
    assert ((ledger.paid >= ledger.base) | (ledger.after == 2000)).all()
    assert ledger.molecule.nunique() == 359
    assert ledger.groupby('method').size().eq(51696).all()
    ledger['filled'] = (ledger.after==2000).astype(int)
    ledger['fixed'] = (ledger.before==2000).astype(int)
    aggregate = ledger.groupby(keys)[['fixed','filled','paid']].sum()
    observed = batches.set_index(keys).loc[aggregate.index]
    columns = ['fixed','filled']
    pd.testing.assert_frame_equal(aggregate[columns],observed[columns])
    np.testing.assert_allclose(aggregate.paid*350 + observed.fee*observed.jobs,
                               observed.spent*1e6,atol=.001,rtol=0)
    assert (batches.after>=0).all()
    batches['lost'] = batches.balance < batches.fee
    paths = batches.groupby(PATH+['method']).agg(
        filled=('filled','sum'), fixed=('fixed','sum'), spent=('spent','sum'),
        jobs=('jobs','sum'), lost=('lost','max'))
    bound = additional('frontier').set_index(PATH)
    assert len(bound)==1728
    chosen = paths.xs('protected',level='method').loc[bound.index]
    pd.testing.assert_frame_equal(bound[['fixed','filled']],chosen[['fixed','filled']])
    assert (bound.filled<=bound['bound']).all()
    assert (bound.feedback_credit<=2).all()
    totals = paths.groupby(level=['volume','base','method']).mean()
    print('Delivered requests, device seconds and launches')
    print(totals.groupby(level=['base','method'])[['filled','spent','jobs']].sum().round(3).to_string())
    print('Loss of access by policy, paired scenarios')
    print(paths.lost.groupby(level=['method','base']).sum().unstack().to_string())
    print('Pathwise benchmarks and required credit')
    metrics = ['one','filled','bound','one_credit','feedback_credit']
    print(bound.groupby(level=['volume','base'])[metrics].mean().groupby(level='base').sum().round(3))
    print('Optimized search, early check versus reserve, 100000 shots')
    low = paths.xs(100000,level='base')
    delta = low.filled.unstack().eval('protected - search_probe')
    losses = low.lost.unstack()
    print(delta.groupby([losses.protected,losses.search_probe]).agg(['size','sum','mean']))
    print('Historical selection and pricing')
    peers = additional('peers_summary')
    print(peers.groupby(['base','method'])[['filled','spent']].sum().round(3).to_string())
    print('Mean turnaround reduction and paired improvement fractions')
    trace = additional('turnaround_trace')
    timing = trace.groupby(['volume','base','method','timed'])[['saved_s','faster','both']].mean()
    print(timing.groupby(level=['base','method','timed']).agg(
        {'saved_s':'sum','faster':'mean','both':'mean'}).round(4).to_string())
    print('Delivery priority')
    timing = additional('timing').query('method=="protected"')
    print(timing.groupby(['base','volume'])[['saved_s','faster','both']].mean().groupby(level='base').agg(
        {'saved_s':'sum','faster':'mean','both':'mean'}).round(4))


def applications():
    for cohort in ['primary','extended']:
        table = pd.read_csv(DATA / ('energy_'+cohort+'.csv'))
        assert (table.decrease>=-1e-8).all()
        print(cohort, 'allocation, newly full, enlarged pools, resolved decreases, decreases over 0.001 hartree')
        for (base, full), rows in table.groupby(['base','full']):
            weights = rows.occurrences
            print(base,full,weights.sum(),weights[rows.decrease>1e-8].sum(),weights[rows.decrease>1e-3].sum())
    graphs = pd.read_csv(DATA/'graphs.csv')
    totals = graphs[graphs.fee*4 == graphs.base].groupby(['base','task','method'])[
        ['fixed','cap','filled','cost','saving']].sum()
    totals['percent'] = 100*totals.saving/(totals.cost+totals.saving)
    print(totals[['fixed','cap','filled','percent']].round(2).to_string())


if __name__ == '__main__':
    delivery()
    applications()
