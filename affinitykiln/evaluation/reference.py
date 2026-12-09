"""Explicit dense objective for bounded numerical comparison."""
from math import fsum
from ..numeric.inner import dot
def dense_loss(sparse,factors,confidence,ridge):
    result=[]
    for u,row in zip(factors.users,sparse.rows):
        observed=dict(row)
        for j,v in enumerate(factors.items):
            s=dot(u,v);result.append(confidence.weight(observed[j])*(1-s)**2 if j in observed else s*s)
    return fsum(result)+ridge*fsum(dot(v,v) for v in (*factors.users,*factors.items))

