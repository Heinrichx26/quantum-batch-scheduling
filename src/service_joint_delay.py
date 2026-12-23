"""Compare contingent pricing and reservation under identical delay windows."""
import argparse

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from quota_turnaround import DEVICE, split_clock
from service_account_report import DATA, KEYS
from service_trials import write


def windows():
    test = next(test for backend, _, test in split_clock() if backend == DEVICE)
    for run, triples in test:
        times = np.r_[triples[0,:2],triples[:,2]]
        np.testing.assert_array_equal(sliding_window_view(times,3),triples)
        yield run, sliding_window_view(times,9).cumsum(1)


def effects(frame, pilot, method='joint_future'):
    sample = frame[frame.method.isin(['protected',method])]
    if pilot:
        sample = sample[sample.volume.eq(sample.volume.iloc[0])]
    keys = KEYS + ['method']
    paths = sample.groupby(keys)[['jobs','filled','spent','compute_ms']].sum().unstack('method')
    reserve = paths.xs('protected',axis=1,level=1)
    joint = paths.xs(method,axis=1,level=1)
    assert joint.index.equals(reserve.index) and not paths.isna().any().any()
    job_delta = reserve.jobs-joint.jobs
    device_cost = joint.spent-reserve.spent
    extra_cpu = (joint.compute_ms-reserve.compute_ms)/1000
    frames = []
    for run, trace in windows():
        avoided = trace[:, reserve.jobs.to_numpy()-1]-trace[:, joint.jobs.to_numpy()-1]
        saved = avoided-device_cost.to_numpy()-extra_cpu.to_numpy()
        frames.append(pd.DataFrame(dict(run=run,windows=len(trace),jobs_saved=job_delta,
            device_cost=device_cost,extra_cpu=extra_cpu,saved=saved.mean(axis=0),
            faster=(saved>0).mean(axis=0),gain=joint.filled-reserve.filled),index=paths.index).reset_index())
    return pd.concat(frames, ignore_index=True)


def main(pilot):
    joint = pd.read_csv(DATA/'joint_worker.csv').assign(method='joint_future')
    reserve = pd.read_csv(DATA/'worker.csv').assign(method='protected')
    confirmed = effects(pd.concat([joint,reserve]),pilot)
    repeated = effects(pd.read_csv(DATA/'regroup.csv'),pilot)
    recourse = pd.read_csv(DATA/'recourse_worker.csv').assign(method='joint_recourse')
    optional = effects(pd.concat([recourse,reserve]),pilot,'joint_recourse')
    transfer = effects(pd.read_csv(DATA/'transfer.csv'),pilot,'joint_recourse')
    table = pd.concat([confirmed.assign(cohort='original'), repeated.assign(cohort='regroup'),
                       optional.assign(cohort='recourse'), transfer.assign(cohort='transfer')])
    assert table.groupby(['cohort']+KEYS).windows.sum().eq(100).all()
    totals = table.groupby(['cohort','base'])[['jobs_saved','device_cost','extra_cpu','saved','gain']].mean()
    if not pilot:
        totals *= 12
    totals['crossing'] = (totals.device_cost+totals.extra_cpu)/totals.jobs_saved.where(totals.jobs_saved>0)
    print(totals.round(4).to_string())
    if not pilot:
        write(table,'joint_delay')


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('stage',choices=['pilot','full'])
    main(cli.parse_args().stage=='pilot')
