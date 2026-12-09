"""Bind user and item half-updates into a single completed model version."""
from dataclasses import dataclass
from math import isfinite
from ..factors import Factors
from .half import half
from .objective import loss
@dataclass(frozen=True)
class Round:
    factors:Factors
    loss:float
    residual:float

def update(sparse,factors,confidence,ridge):
    if not isfinite(ridge) or ridge <= 0 or len(sparse.rows) != len(factors.users) or len(sparse.columns) != len(factors.items):raise ValueError('ridge must be positive')
    u,a=half(sparse.rows,factors.items,confidence,ridge);v,b=half(sparse.columns,u,confidence,ridge)
    result=Factors(u,v,factors.generation+1)
    return Round(result,loss(sparse,result,confidence,ridge),max(a,b))

