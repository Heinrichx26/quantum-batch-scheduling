import numpy as np

from prefix_peers import RULES


def select(scores, rng, draws):
    k, size = scores.shape
    order = rng.permutation(k)
    seq = rng.integers(0, size, (k, draws))
    values = scores[order[:, None], seq]
    binary = (rng.random(values.shape) < values).astype(float)
    yield "equal_sim", order[np.argmax(values[:, : draws // k].mean(1))], draws
    for name, selector in RULES.items():
        stream = binary if name in ("DDOA", "TCB") else values
        chosen, counts = selector.select(stream, draws)
        assert counts.min() > 0 and counts.sum() <= draws
        yield name, order[chosen], int(counts.sum())
