"""Recover graph costs using the stored circuit and measurement order."""

import numpy as np
from numba import njit


def label(node):
    if isinstance(node,int):
        return node
    s = node.state
    return s['x'] if 'x' in s else (s['row'],s['col'])


def couplings(graph,initial,final,family):
    wires = {label(q):i for i,q in enumerate(initial)}
    final_order = [wires[label(q)] for q in final]
    assert sorted(final_order)==list(range(len(wires)))
    adj = graph.state['_adj']
    assert len(adj)==len(wires)
    def column(node):
        index = label(node)
        # The 3-regular archive stores columns in logical node order.
        # SK rows need the final permutation of the swap network.
        if family=='3-regular-problems':
            return index
        return final_order[index] if isinstance(index,int) else wires[index]
    edges = []
    for u,links in adj.items():
        i = column(u)
        for v,info in links.items():
            j = column(v)
            w = info['weight']
            assert w in (-1,1) and i!=j
            if i<j:
                edges.append((i,j,int(w)))
    assert len(edges)*2==sum(map(len,adj.values()))
    return np.array(edges,dtype=np.int64)


@njit
def energies(bits,edges):
    out = np.zeros(len(bits),np.int16)
    for i in range(len(bits)):
        value = 0
        for left,right,w in edges:
            if bits[i,left]==bits[i,right]:
                value += w
            else:
                value -= w
        out[i] = value
    return out
