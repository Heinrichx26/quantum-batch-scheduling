"""Two online stopping rules for the Sycamore optimal-angle benchmarks.

Run sycamore_source.py first. Raw graphs and measurements stay local. Published
results contain aggregate service metrics. Read literal fields, never unpickle.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from sycamore_archive import read_data
from sycamore_source import FOLDER, FILES
from sycamore_data import couplings, energies

ALPHA = .05
RATE = .10
ERROR = .005
PSI = -np.log1p(-RATE) - RATE
BOUND = np.log(2/ALPHA)
ORDERS = np.arange(1, 50001)
OUTPUT = FOLDER / 'graphs.csv'


def trace(record, archive):
    devices, arrays, wires, final, families, graphs, _, _ = archive
    i = record.Index
    assert devices[i] == record.device_name and families[i] == record.problem_generation_id
    bits = np.frombuffer(arrays[i].state[-1], np.uint8).reshape(50000, record.n_qubits)
    edges = couplings(graphs[i], wires[i], final[i], families[i])
    score = energies(bits, edges)
    assert abs(score.mean()-record.energy) < 1e-8
    assert abs(score.std(ddof=1)/np.sqrt(len(score))-record.err) < 1e-8
    assert record.min_c <= score.min() and score.max() <= record.max_c
    normalized = (score-record.min_c)/(record.max_c-record.min_c)
    cumulative = normalized.cumsum()
    predictions = np.r_[.5, cumulative[:-1]/ORDERS[:-1]]
    variance = np.square(normalized-predictions).cumsum()
    radius = (BOUND + PSI*variance)/(RATE*ORDERS)
    return score, cumulative, variance, radius


def first(events):
    return int(events.argmax()+1) if events.any() else len(events)+1


def extract(pilot):
    table = pd.read_json(FOLDER/FILES[1][0])
    assert len(table) == 1850 and not table.simulator.any()
    archive = read_data(len(table))
    if pilot:
        table = table[table.instance_i == 0].groupby(['problem_generation_id', 'p']).tail(3)
    rows = []
    variances = np.empty((1850,50000//32))
    for record in table.itertuples():
        score, cumulative, variance, radius = trace(record, archive)
        hit = first(score <= record.min_c)
        precision = first(radius <= ERROR)
        if precision <= len(ORDERS):
            assert radius[precision-1] <= ERROR and (radius[:precision-1] > ERROR).all()
        row = dict(run=record.Index, family=record.problem_generation_id, qubits=record.n_qubits,
                   layer=record.p, instance=record.instance_i, optimum=hit, precision=precision)
        variances[record.Index] = variance[31::32]
        assert variances[record.Index,511]==variance[16383]
        for budget in (8192, 16384, 24576):
            limit = min(budget, hit)
            row[f'gap{budget}'] = (score[:limit].min()-record.min_c)/(record.max_c-record.min_c)
            row[f'var{budget}'] = variance[budget-1]
        for budget in (8192, 16384, 24576):
            limit = min(2*budget, hit)
            row[f'best{budget}'] = (score[:limit].min()-record.min_c)/(record.max_c-record.min_c)
        rows.append(row)
    frame = pd.DataFrame(rows)
    print(frame.groupby('family')[['optimum', 'precision']].agg(['count','min','median','max']))
    for budget in (8192, 16384, 24576):
        for task in ('optimum', 'precision'):
            print(task, budget, 'fixed/cap', sum(frame[task] <= budget), sum(frame[task] <= 2*budget))
    if not pilot:
        assert frame.run.is_unique and len(frame)==1850
        with OUTPUT.with_suffix('.part').open('wb') as raw:
            np.save(raw,variances,allow_pickle=False)
        OUTPUT.with_suffix('.part').replace(OUTPUT.with_suffix('.npy'))
        tmp = OUTPUT.with_suffix('.part')
        frame.to_csv(tmp, index=False)
        tmp.replace(OUTPUT)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('stage', choices=['pilot','full'])
    extract(cli.parse_args().stage == 'pilot')
