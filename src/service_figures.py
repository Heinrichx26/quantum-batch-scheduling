"""Plot the cost of shorter turnaround from stored stream-level results."""
from pathlib import Path

from tsc_figures import INK, OUT, export, np, pd, plt

DATA = Path(__file__).resolve().parents[1] / 'results' / 'study' / 'service'


def metrics():
    table = pd.read_csv(DATA / 'frontier.csv')
    timing = pd.read_csv(DATA / 'timing.csv')
    delayed = pd.read_csv(DATA / 'turnaround.csv')
    measured = pd.read_csv(DATA / 'turnaround_trace.csv')
    primary = table[table.base == 100000].groupby('volume')
    reserve = delayed.query('base==100000 and method=="rigid" and timed').groupby('volume')
    seen = timing.query('base==100000 and method=="protected"').groupby('volume')
    clock = measured.query('base==100000 and method=="rigid" and timed').groupby('volume')
    first = primary.filled.mean() - primary.fixed.mean()
    second = reserve.filled.mean() - reserve.reference.mean()
    data = pd.concat([first, second, seen.saved_s.mean(), clock.saved_s.mean()], axis=1)
    data.columns = ['full', 'timed', 'saved', 'saved_timed']
    assert data.shape == (12, 4) and data.notna().all().all()
    return data.loc[['extension'+str(j) for j in range(12)]]


def turnaround():
    data = metrics()
    y = np.arange(1, 13)
    fig, axes = plt.subplots(1, 2, figsize=(3.17, 1.96), sharey=True,
                             gridspec_kw={'wspace': .11})
    groups = [('full', 'timed', 'Extra deliveries', [0, 1, 2, 3, 4], (-.30, 4.17)),
              ('saved', 'saved_timed', 'Seconds saved', [-20, 0, 20, 40], (-24, 53))]
    for ax, (first, second, title, ticks, bounds) in zip(axes, groups):
        ax.set(xlabel=title, ylim=(12.65, .35), yticks=y, xticks=ticks, xlim=bounds)
        ax.grid(axis='y', color='#e5e9eb', lw=.46)
        ax.axvline(0, lw=.75, color='#565f63', ls=(0,(2,2)))
        ax.hlines(y, data[first], data[second], color='#9ba6ae', lw=1.1)
        ax.plot(data[first], y, 'o', color=INK, ms=3.6, label='Delivery priority')
        ax.plot(data[second], y, 's', mec='#a24313', mew=1, mfc='white', ms=3.5,
                label='Delay reserve')
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y', length=0)
    axes[0].set_ylabel('Stream')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='lower center', ncol=2,
               bbox_to_anchor=(.51,.87), handlelength=1., handletextpad=.28, columnspacing=1.4)
    OUT.mkdir(parents=True,exist_ok=True)
    export(fig,'turnaround')


if __name__ == '__main__':
    turnaround()
