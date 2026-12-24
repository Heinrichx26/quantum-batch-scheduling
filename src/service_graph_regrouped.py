"""Paired arrival permutations and a matched check of supplement timing."""
import argparse

import numpy as np
import pandas as pd

from publication_data import service_input
from service_graph_limits import (
    HORIZON, OUTPUT, RESULTS, combined_orders, purchase, replay, workload,
)

LIMITS = (0, 1, 2, 5, 19)


def matched(batches, task, base, fee, limit):
    """Follow the deferred controller's states and carry any savings separately."""
    cash = fee
    remaining = limit
    saved = 0
    for step, (batch, training) in enumerate(batches):
        if not remaining or cash < fee:
            break
        later = int(step < HORIZON - 1)
        first, extra = combined_orders(training, base, fee, cash, later, True)
        merged, tail = combined_orders(training, base, fee, cash, later, False)
        np.testing.assert_array_equal(first + extra, merged)
        assert not tail.any()
        deferred = purchase(batch, training, task, base, fee, cash, later, 'deferred')
        combined = purchase(batch, training, task, base, fee, cash, later, 'combined')
        hits = batch[task].to_numpy()
        all_short_complete = np.all((first >= base) | (hits <= first))
        avoidable = int(extra.any() and all_short_complete)
        assert deferred['filled'] == combined['filled']
        assert deferred['jobs'] - combined['jobs'] == avoidable
        assert deferred['cost'] - combined['cost'] == fee * avoidable
        saved += avoidable
        cash = deferred['ending']
        remaining -= deferred['jobs'] - 1
    return saved


def collect(pilot):
    records = pd.read_csv(OUTPUT)
    rows = []
    for partition in range(1, 2 if pilot else 25):
        for index in ([5] if pilot else range(5, 10)):
            for task in ('precision', 'optimum'):
                batches = list(workload(records, index, task, partition))
                for base in (8192, 16384, 24576):
                    fee = base // 4
                    for result in replay(batches, task, base, fee, index, LIMITS):
                        result['partition'] = partition
                        result['saved'] = matched(batches, task, base, fee, result['limit'])
                        rows.append(result)
    return pd.DataFrame(rows)


def report(frame, pilot):
    assert len(frame) == (30 if pilot else 3600)
    keys = ['task', 'base', 'limit', 'partition']
    assert not frame.duplicated(keys + ['instance']).any()
    assert frame.saved.between(0, frame.deferred_extra).all()
    for name in ('protected', 'independent', 'half', 'reserve_buy', 'search_buy',
                 'combined', 'deferred', 'cancel'):
        assert frame[name].between(frame.fixed, frame.bound).all()
        assert frame[name + '_extra'].between(0, frame.limit).all()
        assert (frame[name + '_spent'] <= 185 * frame.base + (HORIZON + 1) * frame.fee).all()
    totals = frame.groupby(keys, as_index=False).sum(numeric_only=True)
    print('Verified', len(frame), 'stream settings')
    for key, sample in totals.groupby(keys[:3]):
        if key[0] != 'precision' or key[1] != 16384:
            continue
        print('Limit', key[2], 'mean saved using deferred orders', sample.saved.mean())
        for name in ('reserve_buy', 'search_buy', 'deferred', 'cancel'):
            delta = sample.combined - sample[name]
            print(name, 'mean difference', delta.mean(), 'wins/ties/losses',
                  int((delta > 0).sum()), int((delta == 0).sum()), int((delta < 0).sum()))
    print(totals.groupby(keys[:3])[
        ['bound', 'reserve_buy', 'search_buy', 'deferred', 'cancel', 'combined', 'combined_extra']
    ].mean().round(2).to_string())


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('stage', choices=('pilot', 'full', 'report'))
    stage = cli.parse_args().stage
    target = RESULTS / 'graph_regrouped.csv'
    if stage == 'report':
        target = service_input(target.name)
        report(pd.read_csv(target), False)
        return
    frame = collect(stage == 'pilot')
    report(frame, stage == 'pilot')
    if stage == 'full':
        RESULTS.mkdir(exist_ok=True, parents=True)
        frame.to_csv(target.with_suffix('.part'), index=False)
        target.with_suffix('.part').replace(target)


if __name__ == '__main__':
    main()
