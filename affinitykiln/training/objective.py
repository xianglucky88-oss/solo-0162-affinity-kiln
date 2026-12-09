"""Compute the exact implicit objective without materializing unobserved pairs."""
from math import fsum, isfinite
from ..numeric.gram import gram
from ..numeric.inner import dot
def loss(sparse,factors,confidence,ridge):
    if len(sparse.rows) != len(factors.users) or len(sparse.columns) != len(factors.items):
        raise ValueError("factor and interaction dimensions differ")
    if not isfinite(ridge) or ridge <= 0:
        raise ValueError("ridge must be finite and positive")
    g=gram(factors.items)
    missing=fsum(dot(u,tuple(dot(row,u) for row in g)) for u in factors.users)
    correction=fsum(confidence.weight(v)*(1-dot(factors.users[i],factors.items[j]))**2-dot(factors.users[i],factors.items[j])**2 for i,row in enumerate(sparse.rows) for j,v in row)
    return missing+correction+ridge*fsum(dot(x,x) for x in (*factors.users,*factors.items))

