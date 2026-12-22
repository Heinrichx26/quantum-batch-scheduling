import numpy as np


def options(events, base, minimum):
    grid = np.unique(np.r_[minimum, events[(events >= minimum) & (events <= base)], base])
    return grid, np.searchsorted(np.sort(events), grid, side="right")


def optimize(times, base, minimum, charge, law="robust", reliability=0.0):
    n, size = times.shape
    assert n and size and 0 < minimum <= base and charge >= 0
    if law not in ("robust", "independent", "single"):
        raise ValueError(law)
    if reliability and (law != "robust" or not 0 < reliability <= 1):
        raise ValueError("Invalid trigger requirement")
    marginal = [options(row, base, minimum) for row in times]
    first = np.empty(n, int)
    solo = np.empty(n, np.int64)
    for i, (grid, count) in enumerate(marginal):
        own = (base - grid) * count * size
        choice = 0 if reliability else own.argmax()
        first[i] = grid[choice]
        solo[i] = own[choice]
    value = -1 if reliability else int(solo.sum())
    # Use integer numerator over size^2 to keep tied policies deterministic.
    answer = None if reliability else (-1, first, np.full(n, base), value / size**2)
    if law == "single" or minimum + charge > base:
        return answer
    masses = np.unique(np.concatenate([k[x <= base - charge] for x, k in marginal]))
    masses = masses[(masses > 0) & (masses >= reliability * size)]
    if not len(masses):
        return answer
    scores = np.empty((n, len(masses)), np.int64)
    initial = np.empty_like(scores)
    checkpoint = np.empty_like(scores)
    for i, (x, k) in enumerate(marginal):
        span = x[:, None] - x[None, :]
        if law == "robust":
            split = span * k[None, :]
            split[span < 0] = -1
            if reliability:
                split[:, 1:] = -1
            earlier = split.argmax(1)
            score = (
                split.max(1)[:, None] * size
                + (base - x[:, None]) * (k[:, None] + masses - size) * size
            )
            best = score.argmax(0)
            initial[i] = x[earlier[best]]
            scores[i] = score.max(0)
            checkpoint[i] = x[best]
        else:
            for j, p in enumerate(masses):
                score = (base - x[None, :]) * k[None, :] * size + (base - x[:, None]) * (
                    k[:, None] - k[None, :]
                ) * p
                score[span < 0] = -1
                b, a = np.unravel_index(score.argmax(), score.shape)
                initial[i, j], checkpoint[i, j], scores[i, j] = x[a], x[b], score[b, a]
        keep = scores[i] <= solo[i]
        initial[i, keep], checkpoint[i, keep], scores[i, keep] = first[i], base, solo[i]
    total = scores.sum(0)
    for i, (x, k) in enumerate(marginal):
        valid = (x <= base - charge) & (k > 0) & (k >= reliability * size)
        if not valid.any():
            continue
        grid, count = x[valid], k[valid]
        ix = masses.searchsorted(count)
        candidate = total[ix] - scores[i, ix] + (base - grid - charge) * count * size
        best = candidate.argmax()
        if candidate[best] > value:
            value = int(candidate[best])
            j = ix[best]
            d, y = initial[:, j].copy(), checkpoint[:, j].copy()
            d[i], y[i] = grid[best], base
            answer = i, d, y, value / size**2
    return answer
