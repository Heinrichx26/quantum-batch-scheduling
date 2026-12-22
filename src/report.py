"""Recompute main comparisons from paired evaluation paths, without running a policy."""
import numpy as np
import pandas as pd

from publication_data import check_inputs, read_table


def report():
    check_inputs()
    audit = read_table('recourse_audit')
    assert len(audit) == 360 and audit.paths.sum() == 2160
    ledger = read_table('delivery_ledger')
    batches = read_table('live_batches')
    keys = ['volume', 'rep', 'base', 'arrival', 'method', 'step']
    assert len(ledger) == 39744 and len(batches) == 3888
    assert not ledger.duplicated(keys + ['molecule']).any()
    assert (ledger.after >= ledger.before).all()
    assert ((ledger.paid >= ledger.base) | (ledger.after == 2000)).all()
    assert (ledger.paid <= 2 * ledger.base).all()
    assert batches.after.min() >= 0
    paired = ledger.groupby(keys).filled.sum().sort_index()
    observed = batches.set_index(keys).filled.sort_index()
    pd.testing.assert_series_equal(paired, observed, check_dtype=False)

    trials = pd.concat([read_table('recourse_trial' + str(i)) for i in (11, 12, 13)])
    primary = trials.query('method == "primary" and target == 2000')
    assert len(primary) == 432 and (primary.spent <= primary.cap).all()
    assert (primary.filled >= primary.reference).all()
    columns = ['reference', 'filled', 'spent', 'best']
    means = primary.groupby(['base', 'volume'])[columns].mean().groupby('base').sum()
    summary = read_table('recourse_summary').query('target == 2000 and method == "primary"')
    np.testing.assert_allclose(means, summary.set_index('base').loc[means.index, columns])
    means['opening'] = read_table('nominal_summary').groupby('base').filled.max()
    means['gain_over_fixed_pct'] = 100 * (means.filled / means.reference - 1)
    means['gain_over_opening_pct'] = 100 * (means.filled / means.opening - 1)
    means['saved_device_s'] = summary.set_index('base').fixed_s - means.spent
    print(means.round(5).to_string())
    delays = read_table('break_even').query('method == "clock"')
    print(delays[['base', 'filled', 'break_even_s']].round(5).to_string(index=False))
    print(f'Checked {len(ledger):,} individual executions across {len(batches):,} batches.')


if __name__ == '__main__':
    report()
