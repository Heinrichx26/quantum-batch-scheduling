import numpy as np


def read(name):
    from publication_data import read_table

    return read_table(name)


def close(a, b):
    np.testing.assert_allclose(a, b, atol=1.0e-7, rtol=0.0)


def compare(a, b, key, cols):
    assert not a.duplicated(key).any() and not b.duplicated(key).any()
    x, y = [z.set_index(key).sort_index() for z in (a, b)]
    assert x.index.equals(y.index)
    close(x[cols].to_numpy(), y[cols].to_numpy())
