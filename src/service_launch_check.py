"""Backward launch-budget recursion and an independent enumeration of purchases."""
import argparse
from functools import lru_cache
from itertools import combinations_with_replacement, product


def backward(releases, costs, order, fee):
    """Minimum initial balance for each extra count and launch limit."""
    horizon = len(order)
    suffix = [[0] for _ in range(horizon + 1)]
    for batch in reversed(order):
        release = releases[batch]
        width = len(suffix[0]) + len(costs[batch]) - 1
        current = [[float('inf')] * width for _ in range(horizon + 1)]
        for slots, row in enumerate(current):
            for later, needed in enumerate(suffix[slots]):
                for count, cost in enumerate(costs[batch]):
                    amount = cost + needed
                    if slots:
                        repair = max(fee + cost, amount - release)
                        spent = max(fee, cost + fee - release + suffix[slots - 1][later])
                        amount = min(amount, spent, repair)
                    index = later + count
                    row[index] = min(row[index], amount)
        suffix = current
    return suffix


@lru_cache(maxsize=None)
def choices(hits, base, fee):
    """Enumerate all nonempty first orders and every attainable settlement."""
    transitions = set()
    grant = len(hits) * base
    for first in product(range(2 * base + 1), repeat=len(hits)):
        if not sum(first):
            continue
        repair = sum(max(0, base - amount) for amount in first)
        contingent = int(repair > 0)
        required = sum(first) - grant + repair + fee * contingent
        final_orders = [range(max(amount, min(hit, base)), 2 * base + 1)
                        for amount, hit in zip(first, hits)]
        for final in product(*final_orders):
            used = int(final != first)
            debit = sum(final) - grant + used * fee
            gain = sum(base < hit <= amount for amount, hit in zip(final, hits))
            transitions.add((max(required, debit), max(contingent, used), used, debit, gain))
    return transitions


def enumerate_delivery(batches, base, fee, cap):
    states = {(cap, fee): 0}
    for hits in batches:
        updated = {}
        for (left, cash), value in states.items():
            for need, reserve, used, debit, gain in choices(hits, base, fee):
                if need <= cash and reserve <= left:
                    key = (left - used, cash - debit)
                    updated[key] = max(updated.get(key, -1), value + gain)
        states = updated
    return max(states.values())


def verify(base, fee):
    from service_launch_limits import ceilings

    pairs = list(combinations_with_replacement(range(1, 2 * base + 2), 2))
    checked = 0
    for batches in product(pairs, repeat=2):
        releases, costs = [], []
        for hits in batches:
            releases.append(sum(max(base - hit, 0) for hit in hits))
            amounts = [0]
            for hit in hits:
                if base < hit <= 2 * base:
                    amounts.append(amounts[-1] + hit - base)
            costs.append(amounts)
        forward = ceilings(releases, costs, (0, 1), fee)
        required = backward(releases, costs, (0, 1), fee)
        for cap, row in enumerate(required):
            best = max(index for index, amount in enumerate(row) if amount <= fee)
            actual = enumerate_delivery(batches, base, fee, cap)
            assert actual == best == forward[cap], (base, fee, cap, batches, actual, best, forward)
            checked += 1
    return checked


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('pilot', 'full'))
    pilot = parser.parse_args().stage == 'pilot'
    cases = [(1, 1)] if pilot else [(base, fee) for base in (1, 2, 3)
                                    for fee in sorted({1, 2, 2 * base})]
    print('Matched forward and backward optima with enumeration on',
          sum(verify(base, fee) for base, fee in cases), 'cases')
