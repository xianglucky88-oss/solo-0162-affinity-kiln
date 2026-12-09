"""Solve a symmetric normal equation and calculate its residual."""
from math import fsum
from .ldlt import decompose
from .inner import dot,norm
def solve(matrix,b):
    l,d=decompose(matrix); n=len(b); y=[0.0]*n; x=[0.0]*n
    for i in range(n): y[i]=b[i]-fsum(l[i][j]*y[j] for j in range(i))
    for i in range(n-1,-1,-1): x[i]=y[i]/d[i]-fsum(l[j][i]*x[j] for j in range(i+1,n))
    return tuple(x)
def residual(a,b,x):return norm(tuple(dot(row,x)-v for row,v in zip(a,b)))

