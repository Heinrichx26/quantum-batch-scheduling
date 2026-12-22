import numpy as np
from numba import njit

from audit_search import score


@njit
def exchange(cost, loads, weights, initial, seed, steps=500):
    np.random.seed(seed)
    plan = initial.copy()
    best = current = score(cost, loads, weights, plan)
    chosen = plan.copy()
    temperature = 1.0
    for _ in range(steps):
        i = np.random.randint(len(plan))
        j = np.random.randint(len(plan) - 1)
        if j >= i:
            j += 1
        plan[i], plan[j] = plan[j], plan[i]
        trial = score(cost, loads, weights, plan)
        if trial < current or np.random.random() < np.exp((current - trial) / temperature):
            current = trial
            if current < best:
                best, chosen = current, plan.copy()
        else:
            plan[i], plan[j] = plan[j], plan[i]
        temperature *= 0.98
    return best, chosen
