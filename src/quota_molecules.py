import numpy as np

from study_config import ROOT

DIRECTORY = ROOT / "data/sqd/lucj"


def first_discoveries(mol, rep):
    with np.load(DIRECTORY / f"{mol.molecule}.npz", allow_pickle=False) as data:
        hits, bits = data["counts"], data["bits"]
    assert hits.sum() == mol.valid and len(hits) == mol.unique
    assert (bits.reshape(len(bits), 2, mol.no).sum(2) * 2 == mol.ne).all()
    rng = np.random.default_rng(156881 + 100 * mol.molecule + rep)
    positions = rng.choice(mol.n, mol.valid, replace=False) + 1
    if not len(hits):
        return np.empty(0, int)
    return np.sort(np.minimum.reduceat(positions, np.r_[0, hits.cumsum()[:-1]].astype(int)))
