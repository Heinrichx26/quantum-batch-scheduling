from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from quota_admission import development, forecasts
from quota_distinct import DATA
from quota_duration import FEE_US, FLAT
from quota_stream import BATCHES


@lru_cache(None)
def sparse(base, target):
    metadata, hits = development(target)
    k = int(np.ceil(np.sqrt(len(metadata))))
    required = (k // 2 + 1) * hits.shape[1]
    reference = forecasts(metadata, target)
    return bool(np.all((base - reference[:, required - 1]) * FLAT < 2 * FEE_US))


def history_meta():
    frames = [pd.read_csv(DATA / (s + ".csv")) for s in ("sample",) + BATCHES]
    meta = pd.concat(frames, ignore_index=True).query('split!="pilot"')
    assert len(meta) == 245 and meta.molecule.is_unique
    return meta


@dataclass
class Law:
    times: np.ndarray
    weights: np.ndarray

    def subset(self, ids):
        return Law(self.times[ids], self.weights[ids])

    def quantiles(self):
        # Legacy admission reads the 48th of 72 sorted times. The empirical
        # inverse CDF gives exactly its requested probability for weighted data.
        count = self.times.shape[1]
        grid = np.arange(1, count + 1) / count
        cumulative = np.cumsum(self.weights, axis=1)
        cumulative[:, -1] = 1.0
        return np.asarray(
            [row[np.searchsorted(cdf, grid - 1e-12)] for row, cdf in zip(self.times, cumulative)]
        )
