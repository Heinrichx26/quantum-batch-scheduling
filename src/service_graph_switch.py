"""Choose a submission policy from historical circuits before replaying arrivals."""
import argparse
from fractions import Fraction
from functools import lru_cache

import numpy as np
import pandas as pd

from service_graph_limits import HORIZON, OUTPUT, RESULTS, purchase, workload
from service_graphs import KEY, execute
from publication_data import service_input


# At a decision with m pending batches and r unused slots, the switch
# compares m/r with a threshold. Include every possible equality exactly.
THRESHOLDS = sorted({Fraction(0)} | {
    Fraction(m, r) for m in range(1, HORIZON + 1) for r in range(1, HORIZON + 1)
})


def historical_stream(bank, held_out, task):
    training = bank[bank.instance != held_out].pivot(index=KEY, columns='instance', values=task)
    assert training.shape == (185, 4) and training.notna().all().all()
    validation = bank[bank.instance == held_out].sample(frac=1, random_state=62020 + held_out)
    for ids in np.array_split(np.arange(len(validation)), HORIZON):
        batch = validation.iloc[ids]
        yield batch, training.loc[pd.MultiIndex.from_frame(batch[KEY])].to_numpy()


def simulator(batches, task, base, fee):
    @lru_cache(maxsize=None)
    def response(step, cash, action):
        batch, training = batches[step]
        later = int(step + 1 < HORIZON)
        if action == 'search':
            result = execute(batch, training, base, fee, cash, later, 'independent', task)
        else:
            result = purchase(batch, training, task, base, fee, cash, later, action)
        return int(result['filled']), int(result['ending']), int(result['jobs']) - 1

    def simulate(limit, threshold):
        cash, remaining, completed = fee, limit, 0
        numerator, denominator = threshold.numerator, threshold.denominator
        for step in range(HORIZON):
            if remaining == 0 or cash < fee:
                action = 'prepaid'
            elif (HORIZON - step) * denominator <= remaining * numerator:
                action = 'search'
            else:
                action = 'combined'
            filled, cash, used = response(step, cash, action)
            completed += filled
            remaining -= used
            assert cash >= 0 and remaining >= 0
        spent = 185 * base + (HORIZON + 1) * fee - cash
        return completed, spent, limit - remaining

    return simulate


def choose(bank, task, base, fee, limits):
    assert set(bank.instance) == set(range(5))
    validation = [simulator(list(historical_stream(bank, i, task)), task, base, fee) for i in range(5)]
    choices = {}
    for limit in limits:
        def score(threshold):
            counts = [run(limit, threshold) for run in validation]
            return -sum(row[0] for row in counts), sum(row[1] for row in counts), threshold

        endpoints = [score(THRESHOLDS[0]), score(THRESHOLDS[-1])]
        best_static = min(endpoints)
        best = min([best_static] + [score(v) for v in THRESHOLDS[1:-1]])
        choices[limit] = best[2], best_static[2], -best[0], -best_static[0]
    return choices


def evaluate(records, reference):
    bank = records[records.instance < 5]
    rows = []
    for (task, base, fee), settings in reference.groupby(['task', 'base', 'fee']):
        choices = choose(bank, task, int(base), int(fee), sorted(settings.limit.unique().tolist()))
        for (partition, index), cases in settings.groupby(['partition', 'instance']):
            assert index >= 5
            batches = list(workload(records, index, task, partition))
            simulate = simulator(batches, task, base, fee)
            for case in cases.itertuples():
                limit = case.limit
                for name, threshold in [('combined', THRESHOLDS[0]), ('search_buy', THRESHOLDS[-1])]:
                    expected = tuple(getattr(case, name + suffix) for suffix in ('', '_spent', '_extra'))
                    assert simulate(limit, threshold) == expected
                tuned, static, score, static_score = choices[limit]
                filled, spent, used = simulate(limit, tuned)
                assert case.fixed <= filled <= case.bound
                rows.append(dict(task=task, base=base, fee=fee, partition=partition, instance=index,
                                 limit=limit, threshold=str(tuned), static_search=int(static > 0),
                                 training=score, training_static=static_score, adaptive=filled,
                                 adaptive_spent=spent, adaptive_extra=used, static=simulate(limit, static)[0]))
    return pd.DataFrame(rows)


def report(result, reference):
    keys = ['task', 'base', 'fee', 'limit']
    assert len(result) == len(reference)
    assert (result.groupby(keys)[['threshold', 'static_search', 'training', 'training_static']].nunique() == 1).all().all()
    assert (result.training >= result.training_static).all()
    pairs = result.merge(reference, on=keys + ['partition', 'instance'], validate='1:1')
    assert len(pairs) == len(result)
    assert pairs.adaptive.between(pairs.fixed, pairs.bound).all()
    assert pairs.adaptive_extra.between(0, pairs.limit).all()
    assert (pairs.adaptive_spent <= 185 * pairs.base + (HORIZON + 1) * pairs.fee).all()
    np.testing.assert_array_equal(pairs.static, np.where(pairs.static_search, pairs.search_buy, pairs.combined))
    print('Checked', len(pairs), 'settings and', len(THRESHOLDS), 'thresholds')
    selected = pairs[(pairs.task == 'precision') & (pairs.fee == 4096) & (pairs.base == 16384)]
    print(selected.groupby('limit')[['threshold', 'static_search', 'training', 'training_static']].first().to_string())
    totals = selected.groupby(['partition', 'limit'])[['combined', 'search_buy', 'static', 'adaptive']].sum()
    print(totals.loc[0].to_string())
    if len(totals.index.levels[0]) > 1:
        print(totals.drop(0).groupby(level=1).mean().round(3).to_string())


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('stage', choices=('pilot', 'full', 'report'))
    stage = cli.parse_args().stage
    target = RESULTS / 'graph_switch.csv'
    original = pd.read_csv(service_input('graph_limits.csv')).assign(partition=0)
    shuffled = pd.read_csv(service_input('graph_regrouped.csv'))
    reference = pd.concat([original, shuffled], ignore_index=True)
    assert len(reference) == 5400
    if stage == 'report':
        report(pd.read_csv(service_input(target.name)), reference)
        return
    if stage == 'pilot':
        selected = (reference.task == 'precision') & (reference.base == 16384) & (reference.fee == 4096)
        reference = reference[selected & reference.limit.isin([0, 2, 5, 19]) & (reference.partition < 2)]
    result = evaluate(pd.read_csv(OUTPUT), reference)
    report(result, reference)
    if stage == 'full':
        result.to_csv(target.with_suffix('.part'), index=False)
        target.with_suffix('.part').replace(target)


if __name__ == '__main__':
    main()
