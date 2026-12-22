from functools import lru_cache

import pandas as pd

from quota_distinct import DATA, Sequence


@lru_cache(None)
def training():
    meta = pd.read_csv(DATA / "sample.csv")
    ids = meta[meta.split.eq("test")].molecule
    assert len(ids) == 28
    return [Sequence(k, 156881 + 100 * k + rep).first for k in ids for rep in range(12)]
