"""Replay hard follow-up limits on the ordered Sycamore tasks."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from service_endpoints import OUTPUT
from publication_data import service_input
from service_graphs import KEY, STEP, execute
from service_control import settle
from service_launch_check import backward

RESULTS = Path(__file__).resolve().parents[1] / 'results' / 'service'
HORIZON = 19


def workload(records, index, task, partition=0):
    history = records[records.instance < 5].pivot(index=KEY, columns='instance', values=task)
    assert history.shape == (185, 5) and history.notna().all().all()
    sample = records[records.instance == index].sample(frac=1, random_state=62020 + index + 100 * partition)
    assert len(sample) == 185
    for ids in np.array_split(np.arange(len(sample)), HORIZON):
        batch = sample.iloc[ids]
        training = history.loc[pd.MultiIndex.from_frame(batch[KEY])].to_numpy()
        yield batch, training


def bounds(batches, task, base, fee):
    fixed = 0
    releases, costs = [], []
    for batch, _ in batches:
        hits = batch[task].to_numpy()
        fixed += int((hits <= base).sum())
        releases.append(int(np.maximum(0, base - hits).sum()))
        gaps = hits[(hits > base) & (hits <= 2 * base)] - base
        costs.append([0] + np.sort(gaps).cumsum().tolist())
    needed = backward(releases, costs, range(HORIZON), fee)
    upper = [fixed + max(k for k, amount in enumerate(row) if amount <= fee) for row in needed]
    assert np.all(np.diff(upper) >= 0)
    return fixed, upper


def prepaid(training, base, cash, future):
    """Cover B for each request and buy supplements using only prior samples."""
    grid = np.arange(base, 2 * base + 1, STEP)
    probabilities = np.mean(training[:, :, None] <= grid, axis=1)
    return base + STEP * settle(probabilities, int(cash) // STEP, future)


def combined_orders(training, base, fee, cash, future, defer):
    """Use the last historical crossing with time slack for short orders."""
    checkpoints = training.max(axis=1)
    screened = STEP * ((105 * checkpoints + 100 * STEP - 1) // (100 * STEP))
    opening = np.minimum(screened, base)
    if np.all(opening == base):
        return prepaid(training, base, cash, future), np.zeros_like(opening)
    # Short requests have zero historical mass above B. Hold one fee to
    # cover their joint failure, even if every short request finishes.
    extra = prepaid(training, base, cash - fee, future) - base
    assert np.all(extra[opening < base] == 0)
    if defer:
        return opening, extra
    return opening + extra, np.zeros_like(opening)


def purchase(batch, training, task, base, fee, cash, future, method):
    if method == 'prepaid':
        opening = prepaid(training, base, cash, future)
        deferred = np.zeros_like(opening)
    else:
        opening, deferred = combined_orders(training, base, fee, cash, future, method in ('deferred', 'cancel'))
    credit = cash + len(batch) * base - int(opening.sum())
    due = np.maximum(base - opening, 0)
    assert credit >= int(due.sum() + deferred.sum()) + fee * int(due.any() or deferred.any())
    hits = batch[task].to_numpy()
    # The only response used by the broker is success by the paid checkpoint.
    repair = np.where(hits <= opening, 0, due)
    if method == 'cancel':
        deferred = np.where(hits <= opening, 0, deferred)
    follow = repair + deferred
    final = opening + follow
    jobs = 1 + int(follow.any())
    cost = int(final.sum() + jobs * fee)
    ending = cash + len(batch) * base + fee - cost
    assert ending >= 0 and (final <= 2 * base).all()
    assert (np.minimum(hits, final) >= np.minimum(hits, base)).all()
    return dict(filled=int((hits <= final).sum()), jobs=jobs, cost=cost, ending=ending)


def replay(batches, task, base, fee, index, limits=range(HORIZON + 1)):
    fixed, upper = bounds(batches, task, base, fee)
    cache = {}
    for cap in limits:
        row = dict(task=task, instance=index, base=base, fee=fee, limit=cap,
                   fixed=fixed, bound=upper[cap])
        for method in ('protected', 'independent', 'half', 'reserve_buy', 'search_buy',
                       'combined', 'deferred', 'cancel'):
            cash, used, filled, spent = fee, 0, 0, 0
            for step, (batch, training) in enumerate(batches):
                action = {'reserve_buy': 'protected', 'search_buy': 'independent'}.get(method, method)
                if used == cap or cash < fee:
                    action = 'fixed' if method in ('protected', 'independent', 'half') else 'prepaid'
                key = (action, step, cash)
                if key not in cache:
                    later = int(step < HORIZON - 1)
                    if action in ('combined', 'deferred', 'cancel', 'prepaid'):
                        cache[key] = purchase(batch, training, task, base, fee, cash, later, action)
                    else:
                        cache[key] = execute(batch, training, base, fee, cash, later, action, task)
                result = cache[key]
                used += result['jobs'] - 1
                filled += result['filled']
                spent += result['cost']
                cash = result['ending']
                assert used <= cap and cash >= 0
            assert fixed <= filled <= upper[cap]
            assert spent + cash == 185 * base + (HORIZON + 1) * fee
            row[method] = filled
            row[method + '_extra'] = used
            row[method + '_spent'] = spent
        yield row


def report(frame, pilot):
    original = pd.read_csv(service_input('graphs.csv'))
    keys = ['task', 'base', 'fee', 'instance']
    assert len(frame) == (40 if pilot else 1800)
    assert not frame.duplicated(keys + ['limit']).any()
    for method in ('protected', 'independent', 'half'):
        expected = original[original.method == method].groupby(keys)[['filled', 'cost', 'jobs']].sum()
        last = frame[frame.limit == HORIZON].set_index(keys)
        for col, ref in [('', 'filled'), ('_spent', 'cost'), ('_extra', 'jobs')]:
            actual = last[method + col] + (HORIZON if ref == 'jobs' else 0)
            np.testing.assert_array_equal(actual, expected.loc[last.index, ref])
    for method in ('protected', 'independent', 'half', 'reserve_buy', 'search_buy', 'combined', 'deferred', 'cancel'):
        assert frame[method].between(frame.fixed, frame.bound).all()
        assert frame[method + '_extra'].between(0, frame.limit).all()
        assert (frame[method + '_spent'] <= 185 * frame.base + (HORIZON + 1) * frame.fee).all()
    zero = frame[frame.limit == 0]
    for method in ('reserve_buy', 'search_buy', 'deferred', 'cancel'):
        np.testing.assert_array_equal(zero[method], zero.combined)
    print('Verified', len(frame), 'limit cases and matched all three original policies at limit 19')
    for key, group in frame.groupby(keys[:3]):
        total = group.groupby('limit').sum(numeric_only=True)
        best = total.bound.iloc[-1]
        print(key, 'fixed, single, best, first limit at best', total.fixed.iloc[0],
              total.bound.iloc[0], best, total.index[total.bound == best].min(),
              'combined at 0, 1, 2, 5, 10, 19', total.loc[[0, 1, 2, 5, 10, 19], 'combined'].tolist())
        if key[1] == 16384 and key[2] == 4096:
            print(total[['bound', 'protected', 'reserve_buy', 'search_buy', 'deferred', 'cancel',
                         'combined', 'combined_extra']].to_string())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('pilot', 'full', 'report'))
    args = parser.parse_args()
    target = RESULTS / 'graph_limits.csv'
    if args.stage == 'report':
        target = service_input(target.name)
        report(pd.read_csv(target), False)
        return
    pilot = args.stage == 'pilot'
    records = pd.read_csv(OUTPUT)
    rows = []
    for task in ('precision', 'optimum'):
        for index in ([5] if pilot else range(5, 10)):
            batches = list(workload(records, index, task))
            for base in ([16384] if pilot else (8192, 16384, 24576)):
                for divisor in ([4] if pilot else (8, 4, 2)):
                    rows.extend(replay(batches, task, base, base // divisor, index))
    frame = pd.DataFrame(rows)
    report(frame, pilot)
    if not pilot:
        RESULTS.mkdir(parents=True, exist_ok=True)
        frame.to_csv(target.with_suffix('.part'), index=False)
        target.with_suffix('.part').replace(target)


if __name__ == '__main__':
    main()
