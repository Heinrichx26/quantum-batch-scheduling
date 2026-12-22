"""Data paths, split identifiers and service parameters."""

from itertools import permutations, product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "sqd" / "fez"
UNIT = 0.00035  # device seconds per shot
FEE = 2.0  # device seconds per logical submission
COHORTS = ("sample", "confirmation", "holdout", "blind", "replication")
TEST = "prospective"
FINAL = "finalcheck"
STAGES = COHORTS + ("timing", "trigger", "external", TEST)
BASES = (100000, 250000)
ORDER = np.asarray(list(permutations(range(3))))
MENU = list(product((20, 40, 50, 60), ("release", "ratio", "midway", "floor")))
