"""Check paired service decisions and report account and controller effects."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / 'results' / 'study' / 'service'
if not DATA.exists():
    DATA = DATA.parent.parent / 'service'
KEYS = ['base','volume','rep','arrival']


def ledger(name):
    data = pd.read_csv(DATA / (name+'.csv'))
    return data[data.volume.str.startswith('extension')].copy()


def check(frame):
    keys = KEYS + ['method','account']
    assert not frame.duplicated(keys + ['step']).any()
    batches = frame.sort_values(keys+['step']).groupby(keys)
    assert batches.size().eq(3).all()
    assert frame.after.ge(0).all() and frame.filled.ge(frame.fixed).all()
    previous = batches.after.shift().fillna(2e6)
    np.testing.assert_allclose(frame.balance, previous.loc[frame.index]+1e6*frame.draw, rtol=0, atol=1e-6)
    assert frame.lost.eq(frame.balance<2e6).all()
    paths = batches.agg(filled=('filled','sum'),spent=('spent','sum'),lost=('lost','max'),
                        jobs=('jobs','sum'),draw=('draw','sum'),final=('after','last'))
    assert paths.draw.between(0,2).all()
    last_stream = paths.index.get_level_values('volume').str.endswith(('extension11','_11'))
    sizes = np.where(last_stream,29,30)
    cap = sizes * paths.index.get_level_values('base') * .00035 + 8
    np.testing.assert_allclose(paths.spent+paths.final/1e6,cap+paths.draw,rtol=0,atol=1e-6)
    assert paths.groupby(level=['base','method','account']).size().eq(864).all()
    return paths


def compare(left, right):
    keys = KEYS + ['method','step']
    cols = ['filled','spent','jobs','balance','after']
    if 'fixed' in left:
        cols.append('fixed')
    actual = left.set_index(keys)[cols].sort_index()
    expected = right.set_index(keys).loc[actual.index, cols]
    pd.testing.assert_frame_equal(actual,expected,check_dtype=False,rtol=0,atol=1e-6)


def access_bounds(repartitioned, pilot=False):
    """Compare feasible reservation with the two pathwise information bounds."""
    original = pd.read_csv(DATA / 'frontier.csv')
    counts = ['fixed', 'one', 'filled', 'bound']
    streams = original.groupby(['base', 'volume'])[counts].mean()
    totals = streams.groupby('base').sum()
    omitted = streams.groupby('base').transform('sum') - streams
    ratio = (omitted.filled - omitted.one) / (omitted.filled - omitted.fixed)
    print('Original groups, lower share after omitting any one stream')
    print(ratio.groupby('base').agg(['min', 'max']).to_string())
    assert not repartitioned.duplicated(KEYS).any()
    groups = repartitioned.groupby(['base', 'study', 'rep'])
    assert groups.size().eq(72).all() and groups.volume.nunique().eq(12).all()
    partitions = groups[counts].sum() / 6
    assert len(partitions) == (6 if pilot else 72)
    for rows in (original, repartitioned):
        assert (rows.fixed <= rows.one).all() and (rows.fixed <= rows.filled).all()
        assert (rows.one <= rows.bound).all() and (rows.filled <= rows.bound).all()
    for table in (totals, partitions):
        table['lower'] = table.filled - table.one
        table['upper'] = table.bound - table.fixed
        table['share'] = table.lower / (table.filled - table.fixed)
    print('Original groups, bounds on the optimal online gain at the fee')
    print(totals.round(6).to_string())
    print('Repartitioned streams, lower bound on the share requiring feedback')
    print(partitions.groupby(['study', 'base']).share.agg(['min', 'mean', 'max']).to_string())


def matched_variants():
    for name in ['dependence','settlement','recourse','transfer']:
        cases = pd.read_csv(DATA / (name+'.csv'))
        for original, frame in cases.groupby(cases.volume.str.startswith('extension')):
            paths = check(frame)
            cohort = 'original' if original else 'regrouped'
            print(name, cohort)
            totals = paths.groupby(level=['base','method'])[['filled','jobs','spent']].sum()/72
            print(totals.round(4).to_string())
            if name=='transfer':
                gaps = paths.jobs.unstack('method').groupby(['base','rep']).mean()
                print('Partitions with fewer submissions per allocation')
                print((gaps.joint_recourse < gaps.protected).groupby('base').sum())
                continue
            reference = 'components' if original else 'regroup'
            joint = frame[frame.method.eq('joint_future')]
            compare(joint, pd.read_csv(DATA / (reference+'.csv')))
            if name=='dependence':
                print((joint[['bound_gap','order_loss']]>1e-7).groupby(joint.base).sum())
            if name=='recourse' and original:
                measured = pd.read_csv(DATA/'recourse_worker.csv').assign(method='joint_recourse')
                assert len(measured) == 5184
                compare(measured,frame)
    delays = pd.read_csv(DATA/'joint_delay.csv')
    assert delays.groupby(['cohort']+KEYS).windows.sum().eq(100).all()
    cols = ['jobs_saved','device_cost','extra_cpu','saved','gain']
    totals = delays.groupby(['cohort','base'])[cols].mean()*12
    totals['crossing'] = (totals.device_cost+totals.extra_cpu)/totals.jobs_saved
    print('Paired delay transfer',totals.round(4).to_string(),sep='\n')


def report():
    original = ledger('confirm')
    accounts = ledger('accounts')
    compare(accounts[accounts.account.eq('fixed')], original)
    compare(accounts[accounts.account.eq('scheduled') & accounts.method.eq('protected')].assign(method='grant'),
            ledger('sensitivity'))
    continuation = ledger('continuation')
    components = ledger('components')
    compare(components[components.method.eq('joint_future')],continuation)
    data = pd.concat([accounts,continuation,components[~components.method.eq('joint_future')]],
                     ignore_index=True)
    paths = check(data)
    regroup = check(pd.read_csv(DATA / 'regroup.csv'))
    for name, method in [('worker','protected'),('joint_worker','joint_future')]:
        actual = pd.read_csv(DATA / (name+'.csv')).assign(method=method, account='fixed')
        expected = data[data.method.eq(method) & data.account.eq('fixed')]
        assert len(actual) == len(expected) == 5184
        compare(actual, expected)
        print(name, '95th percentile in ms', actual.groupby('base').compute_ms.quantile(.95).to_dict())
    print('Regrouped means across twelve layouts')
    print((regroup.groupby(level=['base','method'])[['filled','jobs','spent']].sum()/72).round(4))
    totals = paths.groupby(level=['base','method','account']).sum()
    cols = ['filled','spent','jobs','draw']
    totals[cols] = totals[cols]/72
    print(totals[cols+['lost']].round(4).to_string())
    paired = paths.xs(100000).filled.unstack(['method','account'])
    streams = paired.groupby(level='volume').mean()
    for account in ('fixed','on_demand','scheduled','upfront'):
        delta = streams['protected',account] - streams['search_probe',account]
        print(account, 'reserve minus search', delta.sum(), 'wins/ties/losses',
              (delta>0).sum(), (delta==0).sum(), (delta<0).sum())
    extra = paired['search_probe','on_demand']-paired['search_probe','fixed']
    print('Search, extra completions per stream', extra.groupby(level='volume').sum().tolist())
    joint = paired['joint_future','fixed']
    for method in ['joint_myopic','joint_no_risk','joint','search_probe','protected','no_weight']:
        delta = (joint-paired[method,'fixed']).groupby(level='volume').mean()
        print('Joint minus', method, delta.sum(), 'wins/ties/losses',
              (delta>0).sum(), (delta==0).sum(), (delta<0).sum(), 'range', delta.min(),delta.max())
    renewal = ledger('renewal').set_index(KEYS+['method']).sort_index()
    restored = paths.xs('on_demand',level='account').loc[renewal.index]
    np.testing.assert_allclose(renewal.deposit_us,restored.draw*1e6)
    assert renewal.filled.eq(restored.filled).all()
    print('One-launch limit and observed increase')
    print(renewal.groupby(level=['base','method'])[['one_extra','extra_full']].sum())
    matched_variants()
    access_bounds(pd.read_csv(DATA / 'access.csv'))


if __name__ == '__main__':
    report()
