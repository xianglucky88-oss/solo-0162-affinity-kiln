"""Stable dot products and residual norms for factor vectors."""
from math import fsum,sqrt
def dot(a,b):
    if len(a)!=len(b): raise ValueError('dimension mismatch')
    return fsum(x*y for x,y in zip(a,b))
def norm(a):return sqrt(dot(a,a))

