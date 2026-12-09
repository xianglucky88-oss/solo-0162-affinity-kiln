"""Fit an unseen user against the frozen item generation."""
from math import fsum,isfinite
from ..numeric.gram import gram
from ..numeric.equation import equation
from ..numeric.solve import solve
def fold_in(model,observations):
    ids={v:j for j,v in enumerate(model.catalog.items)}; grouped={}
    for key,strength in observations:
        if key not in ids or not isfinite(strength) or strength<=0:raise ValueError('invalid observed item')
        grouped.setdefault(ids[key],[]).append(strength)
    rows=[(j,fsum(v)) for j,v in sorted(grouped.items())]
    g=gram(model.factors.items); a,b=equation(g,model.factors.items,rows,model.confidence,model.ridge)
    return solve(a,b)

