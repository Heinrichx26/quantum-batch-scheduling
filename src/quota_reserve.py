import numpy as np

from quota_budget import curves
from quota_distinct import QUOTA
from study_config import UNIT

TICK = 100


def evidence(series, used):
    seen = np.array([x.new(d) for x, d in zip(series, used)])
    single = np.array([(x.counts(d) == 1).sum() for x, d in zip(series, used)])
    return seen, single + 0.5, used - single + 0.5


def first_stages(series, base, start, fee, checkpoint, target=QUOTA, unit=UNIT):
    n = len(series)
    initial = np.full(n, start)
    seen, a, b = evidence(series, initial)
    ready = seen >= target
    if ready.all():
        return initial, 1, seen, a, b, 0
    charge = int(np.ceil(fee / unit))
    if ready.sum() * (base - start) < charge:
        return initial, 1, seen, a, b, ready.sum() * (base - start)
    # Maximize expected capacity released by one more checkpoint, independently
    # per lane. Keep the worst-case terminal payment for every unfinished prefix.
    active = ~ready
    width = base - start
    if checkpoint == "release":
        success = curves(a[active], b[active], target - seen[active], np.full(active.sum(), width))
        release = success[:, : width + 1 : TICK] * (width - np.arange(0, width + 1, TICK))
        extra = np.argmax(release, axis=1) * TICK
        extra[extra == 0] = width
    elif checkpoint == "midway":
        extra = width // 2
    elif checkpoint == "floor":
        extra = width
    elif checkpoint == "ratio":
        estimate = (target - seen[active]) * (a[active] + b[active]) / a[active]
        extra = np.clip(np.ceil(estimate / TICK).astype(int) * TICK, TICK, width)
    else:
        raise ValueError(checkpoint)
    used = initial.copy()
    used[active] += extra
    seen, a, b = evidence(series, used)
    spare = (base - used[seen >= target]).sum() - charge
    assert spare >= 0
    return used, 2, seen, a, b, spare
