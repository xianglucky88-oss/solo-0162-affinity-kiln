"""Symmetric LDL factorization with positive pivot checks."""
from math import fsum
def decompose(matrix):
    n=len(matrix); l=[[0.0]*n for _ in range(n)]; d=[0.0]*n
    for i in range(n):
        l[i][i]=1.0
        d[i]=matrix[i][i]-fsum(l[i][k]**2*d[k] for k in range(i))
        if d[i]<=0: raise ArithmeticError('non-positive pivot')
        for j in range(i+1,n): l[j][i]=(matrix[j][i]-fsum(l[j][k]*l[i][k]*d[k] for k in range(i)))/d[i]
    return l,d

