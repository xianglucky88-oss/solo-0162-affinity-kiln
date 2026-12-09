"""Expose weighted positive and baseline normal-equation contributions for a user."""
from ..numeric.inner import dot
from ..numeric.gram import gram
def contributions(model,user,observed):
    vector=model.factors.users[model.catalog.users.index(user)]; table=model.factors.items; ids={key:j for j,key in enumerate(model.catalog.items)}
    g=gram(table); baseline=dot(vector,tuple(dot(row,vector) for row in g))
    return baseline,tuple((key,model.confidence.weight(strength),dot(vector,table[ids[key]])) for key,strength in observed)

