"""Price a shared follow-up and a shortfall on the same law of paid outcomes."""
import numpy as np
from highspy import Highs, HighsModelStatus, HighsVarType
from scipy.sparse import coo_matrix


def optimize(options, fee, slopes, order_rewards=None):
    """Maximize the worst expected lower envelope of affine functions of net release.

    Each row lists pairs (possible release, marginal follow-up probability).
    A prepaid request has the option (0, 0). Slopes must be nonnegative.
    Optional additive rewards depend only on the selected orders.
    """
    assert fee > 0 and slopes and all(s >= 0 for s, _ in slopes)
    end = np.cumsum([len(menu) for menu in options])
    m = int(end[-1])
    start = np.r_[0, end[:-1]]
    release, miss = np.concatenate(options).T
    assert release.min() >= 0 and miss.min() >= 0 and miss.max() <= 1
    # y selects an order, x is the dual failure price for that order.
    # v is the all-success intercept. Disaggregate fee shares and returns by order to tighten the relaxation.
    dim = 2*m + 1 + (2*m+1)*len(slopes)
    value = 2*m
    ceiling = max(rate for rate, _ in slopes) * (release+fee)
    lower = np.zeros(dim)
    upper = np.full(dim, np.inf)
    upper[:m] = 1
    upper[m:2*m] = ceiling
    lower[value:] = -np.inf
    objective = np.zeros(dim)
    if order_rewards is not None:
        objective[:m] = -order_rewards
    objective[value] = -1
    objective[m:2*m] = miss
    rows, columns, numbers, left, right = [], [], [], [], []

    def constrain(pairs, rhs, lhs=-np.inf):
        for col, coefficient in pairs:
            rows.append(len(right))
            columns.append(col)
            numbers.append(coefficient)
        left.append(lhs)
        right.append(rhs)

    for lo, hi in zip(start, end):
        constrain([(j, 1) for j in range(lo, hi)], 1, 1)
    for j in range(m):
        constrain([(m+j, 1), (j, -ceiling[j])], 0)
    for k, (rate, offset) in enumerate(slopes):
        t = value + 1 + (2*m+1)*k
        lower[t:t+1+m] = 0
        upper[t:t+1+m] = rate*fee
        returns = t + 1 + m
        constrain([(value, 1), (t, -1)] + [(returns+j, -1) for j in range(m)], offset-rate*fee)
        for lo, hi in zip(start, end):
            constrain([(t, -1)] + [(t+1+j, 1) for j in range(lo, hi)], 0, 0)
        for j in range(m):
            share = t + 1 + j
            constrain([(share, 1), (j, -rate*fee)], 0)
            constrain([(returns+j, 1), (j, -rate*release[j])], 0)
            constrain([(returns+j, 1), (share, 1), (j+m, -1)], 0)
    matrix = coo_matrix((numbers, (rows, columns)), shape=(len(right), dim)).tocsr()
    model = Highs()
    model.silent()
    model.setOptionValue('mip_feasibility_tolerance', 1e-9)
    model.setOptionValue('mip_rel_gap', 1e-10)
    model.setOptionValue('mip_abs_gap', 1e-9)
    model.setOptionValue('threads', 1)
    model.addVars(dim, lower, upper)
    model.changeColsCost(dim, np.arange(dim), objective)
    model.changeColsIntegrality(m, np.arange(m), [HighsVarType.kInteger]*m)
    model.addRows(len(right), left, right, matrix.nnz, matrix.indptr, matrix.indices, matrix.data)
    model.run()
    if model.getModelStatus() != HighsModelStatus.kOptimal:
        raise RuntimeError(model.modelStatusToString(model.getModelStatus()))
    primal = np.array(model.getSolution().col_value)
    choices = np.array([primal[lo:hi].argmax() for lo,hi in zip(start,end)])
    return choices, -model.getObjectiveValue(), model.getInfo().mip_node_count


def price(penalty, cushion=0.):
    # cushion is incoming balance minus the desired balance after settlement.
    return [(1., 0.), (1.+penalty, penalty*cushion)]


def separate(options, fee, penalty, cushion):
    """Optimize the fee and shortfall under two independently adverse laws."""
    release, miss = np.concatenate(options).T
    gross = release*(1-miss)
    shortfall = [(0., 0.), (penalty, penalty*cushion)]
    # The largest follow-up probability is min(1, sum of miss probabilities).
    fixed, fixed_score, _ = optimize(options, fee, shortfall, gross)
    marginal, marginal_score, _ = optimize(options, fee, shortfall, gross-fee*miss)
    if fixed_score-fee > marginal_score:
        return fixed, fixed_score-fee
    return marginal, marginal_score
