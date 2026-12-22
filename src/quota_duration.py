import numpy as np

from study_config import FEE, UNIT

FEE_US = int(round(FEE * 1e6))
FLAT = int(round(UNIT * 1e6))
BOXES = [(FLAT, FLAT)] + [(250, upper) for upper in [250, 300, 350, 500, 750, 1000]]


def maximum_increase(change, jobs, lower, upper, fee):
    return (jobs - 1) * fee + np.where(change > 0, upper, lower) @ change
