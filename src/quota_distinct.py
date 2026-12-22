import numpy as np
from qiskit_addon_sqd.subsampling import partition_subsample

from study_config import ROOT

DATA = ROOT / "data/sqd/lucj"
QUOTA = 2000
TOTAL = 1500000


class Sequence:
    def __init__(self, molecule, seed):
        self.molecule = molecule
        rng = np.random.default_rng(seed)
        with np.load(DATA / f"{molecule}.npz", allow_pickle=False) as z:
            self.bits, hits = z["bits"], z["counts"]
        # Uniform permutation of the observed multiset, recording only valid positions.
        locations = rng.choice(TOTAL, hits.sum(), replace=False) + 1
        self.ids = np.repeat(np.arange(len(hits)), hits)[locations.argsort()]
        self.shots = np.sort(locations)
        indices = np.sort(np.unique(self.ids, return_index=True)[1])
        self.first = self.shots[indices]
        self.order = self.ids[indices]
        assert len(self.first) == len(hits)

    def new(self, work):
        return self.first.searchsorted(work, side="right")

    def counts(self, work):
        return np.bincount(
            self.ids[: self.shots.searchsorted(work, side="right")], minlength=len(self.bits)
        )

    def delivered(self, work, target=QUOTA):
        return self.order[: min(target, self.new(work))]

    def validate(self, work, seed, target=QUOTA):
        counts = self.counts(work)
        ids = self.delivered(work, target)
        assert target > 0 and target % 2 == 0
        assert (counts[ids] > 0).all() and len(ids) == min(target, np.count_nonzero(counts))
        if not len(ids):
            return 0
        parts = partition_subsample(
            self.bits[ids], counts[ids] / counts.sum(), target // 2, 2, rand_seed=seed
        )
        out = np.concatenate(parts)
        assert len(out) == len(ids) and max(map(len, parts)) <= target // 2
        codes = np.unique(np.packbits(out, axis=1), axis=0)
        expected = np.unique(np.packbits(self.bits[ids], axis=1), axis=0)
        assert len(codes) == len(out) and np.array_equal(codes, expected)
        return len(out)
