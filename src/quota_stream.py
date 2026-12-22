from functools import lru_cache

import numpy as np
import pandas as pd

from quota_distinct import DATA, QUOTA, Sequence
from quota_joint import SOURCES
from quota_molecules import first_discoveries

BATCHES = SOURCES + ("external",)


@lru_cache(7)
def dataset(source, base, rep):
    meta = pd.read_csv(DATA / (source + ".csv"))
    series = [Sequence(k, 156881 + 100 * k + rep) for k in meta.molecule]
    hit = []
    for s, row in zip(series, meta.itertuples()):
        assert np.array_equal(s.first, first_discoveries(row, rep))
        hit.append(s.first[QUOTA - 1] if len(s.first) >= QUOTA else 2 * base + 1)
    return series, np.array(hit), (meta.no * 2).to_numpy()
