"""Render the precision comparison using only the two completed replay tables."""
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = 16384


def read_totals(name, keys):
    path = ROOT / 'results' / 'service' / name
    if not path.is_file():
        path = ROOT / 'results' / 'study' / 'service' / name
    data = pd.read_csv(path)
    rows = data[(data.task == 'precision') & (data.base == BASE)]
    assert rows.groupby(keys).size().eq(5).all()
    totals = rows.groupby(keys)[['combined', 'search_buy']].sum()
    return (totals.combined - totals.search_buy).unstack()


def main():
    original = read_totals('graph_limits.csv', ['fee', 'limit'])
    permutations = read_totals('graph_regrouped.csv', ['partition', 'limit'])
    assert original.shape == (3, 20) and permutations.shape == (24, 5)
    assert original.loc[:, 1:3].gt(0).all().all() and original.loc[:, 4:].lt(0).all().all()
    assert permutations[2].min() == 9 and permutations[5].max() == -7
    mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none',
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.linewidth': 0.65, 'xtick.major.width': 0.65,
                         'ytick.major.width': 0.65, 'axes.unicode_minus': True})
    fig, ax = plt.subplots(figsize=(3.50, 1.61))
    fig.subplots_adjust(left=0.161, right=0.975, top=0.82, bottom=0.265)
    navy, rust = '#19384B', '#B0400B'
    x = original.columns.to_numpy()
    ax.axhline(0, color='#556875', linewidth=0.7, linestyle=(0, (3, 2)))
    ax.fill_between(x, original.min().to_numpy(), original.max().to_numpy(), color='#9BB4C2', alpha=0.8)
    ax.plot(x, original.loc[4096], color=navy, marker='o', markersize=2.5,
            linewidth=1.05, label='Original order')
    for limit in (1, 2, 5, 19):
        sample = permutations[limit]
        mean = sample.mean()
        bounds = np.array([[mean - sample.min()], [sample.max() - mean]])
        ax.errorbar(limit, mean, yerr=bounds, fmt='s', linewidth=0.95,
                    color=rust, markerfacecolor='white', markersize=3.0, capsize=2.0,
                    label='24 permutations' if limit == 1 else None)
    ax.set_xlim(-0.35, 19.75)
    ax.set_ylim(-42, 42)
    ax.xaxis.set_major_locator(FixedLocator([0, 2, 4, 6, 8, 10, 12, 14, 16, 19]))
    ax.yaxis.set_major_locator(FixedLocator([-40, -20, 0, 20, 40]))
    ax.set_xlabel('Follow-ups allowed per stream', labelpad=1.2)
    ax.set_ylabel('Delivery difference', labelpad=1.0)
    ax.tick_params(axis='both', length=2.4, pad=1.7)
    ax.legend(loc='lower center', bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False,
              handletextpad=0.45, handlelength=1.5, columnspacing=1.3, borderaxespad=0)
    dest = ROOT / 'article' / 'figures'
    dest.mkdir(exist_ok=True, parents=True)
    for ext in ('pdf', 'svg'):
        fig.savefig(dest / ('limits.' + ext))
    plt.close(fig)


if __name__ == '__main__':
    main()
