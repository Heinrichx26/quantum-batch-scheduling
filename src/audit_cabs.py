import didppy as dp
import numpy as np


def run(table, w, limit=1.0):
    n = len(table.price)
    valid = [np.flatnonzero(np.isfinite(c)) for c in table.price]
    choices = np.zeros((n, max(map(len, valid))), dtype=int)
    for i, v in enumerate(valid):
        choices[i, : len(v)] = v
    rows = np.arange(n)[:, None], choices
    cost = table.price[rows]
    loads = table.load[rows]
    m = dp.Model(float_cost=True)
    layer = m.add_element_var(object_type=m.add_object_type(number=n + 1), target=0)
    available = m.add_int_table(list(map(len, valid)) + [0])
    m.add_base_case([layer == n])
    price = m.add_float_table(cost.tolist())
    active = np.flatnonzero(loads.max(axis=(0, 1)) > 0.0)
    free = [m.add_float_var(target=1.0) for k in active]
    factors = [m.add_float_table(loads[:, :, k].tolist()) for k in active]
    for j in range(choices.shape[1]):
        increment = price[layer, j]
        effects = [(layer, layer + 1)]
        for k, var, t in zip(active, free, factors):
            increment = increment + float(w[k]) * var * t[layer, j]
            effects.append((var, var * (1.0 - t[layer, j])))
        m.add_transition(
            dp.Transition(
                name=str(j),
                preconditions=[layer < n, available[layer] > j],
                effects=effects,
                cost=increment + dp.FloatExpr.state_cost(),
            )
        )
    # Remaining minimum private costs and unavoidable activation probabilities.
    suffix = np.zeros(n + 1)
    loads_min = np.ones((n + 1, len(w)))
    for i in range(n - 1, -1, -1):
        suffix[i] = suffix[i + 1] + min(cost[i])
        loads_min[i] = loads_min[i + 1] * (1.0 - loads[i].min(axis=0))
    bound = m.add_float_table(suffix.tolist())[layer]
    for k, var in zip(active, free):
        bound = bound + var * m.add_float_table((w[k] * (1.0 - loads_min[:, k])).tolist())[layer]
    m.add_dual_bound(bound)
    res = dp.CABS(m, quiet=True, initial_beam_size=16, time_limit=limit, threads=1).search()
    if res.cost is None:
        return None, False, res.expanded
    selected = np.array([choices[i, int(t.name)] for i, t in enumerate(res.transitions)])
    assert len(selected) == n
    return selected, res.is_optimal, res.expanded
