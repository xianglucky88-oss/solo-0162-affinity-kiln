"""Find the highest scoring eligible products with deterministic tie handling."""
from heapq import nsmallest
from .scoring import score
def rank(model,vector,k,excluded=(),available=None):
    if k<0:raise ValueError('negative requested count')
    excluded=set(excluded); allowed=None if available is None else set(available)
    return tuple(nsmallest(k,((key,s) for key,s in score(model,vector) if key not in excluded and (allowed is None or key in allowed)),key=lambda x:(-x[1],x[0])))

