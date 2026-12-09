"""Score a specific identity or external factor against indexed items."""
from ..numeric.inner import dot
def score(model,vector):return tuple((key,dot(vector,v)) for key,v in zip(model.catalog.items,model.factors.items))
def user_vector(model,key):
    if key not in model.catalog.users:raise ValueError('unknown user')
    return model.factors.users[model.catalog.users.index(key)]

