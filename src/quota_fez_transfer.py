import numpy as np

from quota_distinct import Sequence
from study_config import OUT


class FezRequest(Sequence):
    def __init__(self, entry, rep):
        self.molecule = entry.molecule
        with np.load(OUT / f"{entry.molecule}_{entry.groups}.npz", allow_pickle=False) as data:
            self.bits = data["bits"]
            ids, counts = data["ids"], data["amounts"]
        assert len(counts) == entry.circuits and len(self.bits) == entry.distinct
        rng = np.random.default_rng([39000, entry.molecule, entry.groups, rep])
        places = rng.permutation(entry.circuits)
        length = entry.shots // entry.circuits
        positions = np.empty(len(ids), np.int32)
        offset = 0
        for position, hits in zip(places, counts):
            if hits:
                local = rng.choice(length, hits, replace=False)
                positions[offset : offset + hits] = 1 + position + entry.circuits * local
                offset += hits
        assert offset == len(ids)
        order = positions.argsort()
        self.shots = positions[order]
        self.ids = ids[order]
        assert np.all(np.diff(self.shots) > 0) and self.shots[-1] <= entry.shots
        first = np.full(len(self.bits), entry.shots + 1, int)
        np.minimum.at(first, self.ids, self.shots)
        self.order = first.argsort()
        self.first = first[self.order]
        assert self.first[-1] <= entry.shots and (np.diff(self.first) > 0).all()
