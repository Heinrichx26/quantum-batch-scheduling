import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from study_config import ROOT


def delays():
    path = ROOT / "data/vqe"
    records = pd.read_csv(path / "calculations.csv")
    raw = pd.read_csv(path / "iterations.csv")
    cases = records[records.execution_strategy.eq("single-job") & records.resilience_level.eq(0)]
    for row in cases.itertuples():
        data = raw[raw.calculation_id.eq(row.calculation_id)].sort_values("evaluation_index")
        assert len(data) == row.objective_evaluations
        assert np.array_equal(data.evaluation_index, np.arange(len(data)) + 1)
        excess = (data.elapsed_wall_time_seconds - data.quantum_time_seconds).to_numpy()
        assert (excess >= 0.0).all() and len(excess) >= 3
        yield row.backend, row.calculation_id, sliding_window_view(excess, 3)
