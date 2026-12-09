"""Update one side using an immutable opposite generation."""
from ..numeric.gram import gram
from ..numeric.equation import equation
from ..numeric.solve import solve,residual
def half(rows,opposite,confidence,ridge):
    g=gram(opposite); result=[]; error=0.0
    for row in rows:
        a,b=equation(g,opposite,row,confidence,ridge); x=solve(a,b);result.append(x);error=max(error,residual(a,b,x))
    return tuple(result),error

