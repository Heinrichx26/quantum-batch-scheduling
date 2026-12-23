"""Lowest Ritz value in a nested set of measured, spin-valid determinants."""
import argparse
from itertools import combinations, product
from math import comb
import re

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from threadpoolctl import threadpool_limits

from service_archive import DATA


def integrals(key):
    path = DATA/'fcidump'/f'{key}.fcidump'
    with path.open() as stream:
        orbitals, electrons = map(int,re.findall(r'\d+',stream.readline())[:2])
        for line in stream:
            if '&END' in line:
                break
        fields = np.loadtxt(stream)
    i,j,k,l = fields[:,1:].astype(int).T - 1
    pairs = k >= 0
    singles = (i>=0) & ~pairs
    constant = fields[i<0,0].item()
    h = np.zeros((orbitals,orbitals))
    h[i[singles],j[singles]] = fields[singles,0]
    h[j[singles],i[singles]] = fields[singles,0]
    eri = np.zeros((orbitals,)*4)
    a,b,d,e = (ix[pairs] for ix in (i,j,k,l))
    for x,y in ((a,b),(b,a)):
        for u,v in ((d,e),(e,d)):
            eri[x,y,u,v] = fields[pairs,0]
            eri[u,v,x,y] = fields[pairs,0]
    return electrons, h, eri, constant


def occupations(strings):
    """Right half is alpha. Its rightmost bit occupies spatial orbital zero."""
    assert strings.ndim == 2 and strings.shape[1]%2 == 0
    return np.ascontiguousarray(strings[:, ::-1])


@njit
def pair(eri, p,q,r,s,n):
    if p//n == r//n and q//n == s//n:
        return eri[p%n,r%n,q%n,s%n]
    return 0.


@njit
def antisymmetric(eri,p,q,r,s,n):
    return pair(eri,p,q,r,s,n) - pair(eri,p,q,s,r,n)


@njit
def project(bits,h,eri,constant):
    n = len(h)
    size = len(bits)
    electrons = int(bits[0].sum())
    occupied = np.empty((size,electrons),np.int32)
    rank = np.zeros((size,2*n),np.int32)
    out = np.zeros((size,size))
    for i in range(size):
        occupied[i] = np.flatnonzero(bits[i])
        val = constant
        for j,p in enumerate(occupied[i]):
            rank[i,p] = j
            val += h[p%n,p%n]
            for q in occupied[i,:j]:
                val += antisymmetric(eri,p,q,p,q,n)
        out[i,i] = val
    left = np.empty(2,np.int32)
    right = np.empty(2,np.int32)
    for i in range(size):
        for j in range(i):
            degree = 0
            for p in occupied[i]:
                if not bits[j,p]:
                    if degree == 2:
                        degree = 3
                        break
                    left[degree] = p
                    degree += 1
            if degree > 2:
                continue
            pos = 0
            for r in occupied[j]:
                if not bits[i,r]:
                    right[pos] = r
                    pos += 1
            assert degree == pos and degree > 0
            p,r = left[0],right[0]
            parity = rank[i,p]+rank[j,r]
            if degree == 1:
                val = h[p%n,r%n] if p//n == r//n else 0.
                for q in occupied[i]:
                    if q != p:
                        val += antisymmetric(eri,p,q,r,q,n)
            else:
                q,s = left[1],right[1]
                parity += rank[i,q]+rank[j,s]
                val = antisymmetric(eri,p,q,r,s,n)
            out[j,i] = out[i,j] = -val if parity%2 else val
    return out


def lowest(matrix):
    if len(matrix)<50:
        return np.linalg.eigvalsh(matrix)[0]
    # Isolated determinants are exact one-dimensional blocks. Exclude them
    # from Arnoldi iteration and compare their energies explicitly.
    connected = np.count_nonzero(matrix,axis=1) > (matrix.diagonal()!=0).astype(int)
    if not connected.all():
        isolated = np.diagonal(matrix)[~connected].min()
        if not connected.any():
            return float(isolated)
        return min(isolated,lowest(matrix[np.ix_(connected,connected)]))
    shift = np.diagonal(matrix).min()+1.
    sparse = csr_matrix(matrix)
    sparse.setdiag(sparse.diagonal()-shift)
    guess = np.random.default_rng(7551).normal(size=len(matrix))
    vals, vectors = eigsh(sparse,k=1,which='SA',v0=guess,tol=1e-11)
    residual = sparse@vectors[:,0]-vals[0]*vectors[:,0]
    assert np.linalg.norm(residual) < 1.e-8
    return float(shift+vals[0])


def brute(bits,h,eri,constant):
    # Independent second-quantized construction by acting with the four operators.
    n = len(h)
    columns = {tuple(row):i for i,row in enumerate(bits)}
    out = np.eye(len(bits))*constant
    for i,start in enumerate(bits):
        for length in (2,4):
            for terms in product(range(2*n), repeat=length):
                state = start.copy()
                sign = 1
                for t,pos in enumerate(terms):
                    if state[pos] != (t<length//2):
                        break
                    sign *= (-1)**int(state[:pos].sum())
                    state[pos] = not state[pos]
                else:
                    j = columns.get(tuple(state))
                    if j is None:
                        continue
                    if length==2:
                        r,p = terms
                        if p//n == r//n:
                            out[j,i] += sign*h[p%n,r%n]
                    else:
                        r,s,q,p = terms
                        if p//n == r//n and q//n == s//n:
                            out[j,i] += .5*sign*eri[p%n,r%n,q%n,s%n]
    return out


def check():
    n = 3
    rng = np.random.default_rng(4598)
    h = rng.normal(size=(n,n))
    h += h.T
    g = rng.normal(size=(n,n,n,n))
    g = g + g.swapaxes(0,1)
    g = g + g.swapaxes(2,3)
    g = g + g.transpose(2,3,0,1)
    for na,nb in [(1,1),(2,1),(2,2)]:
        states = product(combinations(range(n),na),combinations(range(n,2*n),nb))
        bits = np.array([[i in a+b for i in range(2*n)] for a,b in states])
        assert len(bits)==comb(n,na)*comb(n,nb)
        np.testing.assert_allclose(project(bits,h,g,1.2),brute(bits,h,g,1.2),atol=1e-11)
    print('Operator checks passed')


def pilot():
    check()
    ne,h,g,const = integrals(53)
    with np.load(DATA/'lucj/53.npz',allow_pickle=False) as archive:
        frequent = archive['bits'][[archive['counts'].argmax()]]
    expected = np.tile(np.arange(len(h)) < ne//2,2)[None,:]
    np.testing.assert_array_equal(occupations(frequent),expected)
    orbital = np.diag(h) + (2*np.einsum('iijj->ij',g)-np.einsum('ijji->ij',g))[:,:ne//2].sum(1)
    assert orbital[:ne//2].max() < orbital[ne//2:].min()
    reference = const + np.sum((np.diag(h)+orbital)[:ne//2])
    np.testing.assert_allclose(project(occupations(frequent),h,g,const)[0,0],reference,atol=1e-10,rtol=0.)
    print('Closed shell, molecule 53',reference)
    with np.load(DATA/'lucj/53.npz',allow_pickle=False) as archive:
        bits = occupations(archive['bits'][:2000])
    assert bits.shape[1]==2*len(h) and (bits.sum(1)==ne).all()
    matrix = project(bits,h,g,const)
    before, after = lowest(matrix[:1000,:1000]), lowest(matrix)
    with threadpool_limits(limits=1):
        np.testing.assert_allclose(after, np.linalg.eigvalsh(matrix)[0], atol=1.e-8,rtol=0)
    assert before >= after-1e-8
    assert np.count_nonzero(matrix) > len(matrix)
    print('53',before,after,'nonzero off diagonal',np.count_nonzero(matrix)-len(matrix))


if __name__=='__main__':
    pilot()
