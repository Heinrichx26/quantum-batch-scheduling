"""Transfer measured delays to the original and additional molecular streams."""
import argparse
from pathlib import Path

import pandas as pd

from publication_data import service_input

from quota_recourse_audit import elapsed
from service_control import FEE, UNIT

RESULTS = Path(__file__).resolve().parents[1] / 'results'
SERVICE = RESULTS / 'service'


def run(pilot):
    # The original timing table is an independent check on units and weights.
    historical = pd.read_csv(RESULTS/'study'/'quota_wall_paths.csv')
    cached = pd.read_csv(RESULTS/'study'/'quota_wall_timing.csv')
    original = elapsed(historical[historical.method == 'primary'])
    expected = cached[cached.method == 'primary'].drop(columns='method')
    names = ['volume', 'base', 'run']
    pd.testing.assert_frame_equal(original.set_index(names).sort_index(), expected.set_index(names).sort_index())
    study = pd.read_csv(service_input('confirm.csv'))
    study = study[study.volume.str.startswith('extension')]
    if pilot:
        study = study[(study.rep == 0) & (study.volume == 'extension0')]
    methods = ['protected', 'search', 'search_probe', 'paired', 'previous', 'single']
    rows = []
    for method in methods:
        paths = study[study.method == method].groupby(['volume','rep','base','arrival'])
        data = paths[['n','fixed','filled','spent','jobs']].sum().reset_index()
        data['cap'] = (data.n*data.base*UNIT + 4*FEE)/1e6
        data['reference'] = data.fixed
        rows.append(elapsed(data).assign(method=method))
    table = pd.concat(rows,ignore_index=True)
    blocks = table.groupby(['base','method','volume'])
    assert (blocks.windows.sum()==100).all()
    summary = blocks[['saved_s','faster','more','both']].mean().groupby(level=[0,1]).agg(
        {'saved_s':'sum', 'faster':'mean', 'more':'mean', 'both':'mean'})
    print(summary.round(4).to_string())
    if not pilot:
        assert len(table) == 12*2*6*len(methods)
        SERVICE.mkdir(exist_ok=True, parents=True)
        dest = SERVICE/'timing.csv'
        table.to_csv(dest.with_suffix('.part'),index=False)
        dest.with_suffix('.part').replace(dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['pilot','full'])
    run(parser.parse_args().stage == 'pilot')
