"""Compute recall and discounted rank for held-out single-item judgments."""
from math import log2,fsum
def metrics(rankings,held):
    if not held:raise ValueError('empty holdout')
    positions=[]
    for user,item in held.items():
        ranked=[r[0] for r in rankings[user]];positions.append(ranked.index(item)+1 if item in ranked else None)
    return sum(x is not None for x in positions)/len(positions),fsum(1/log2(x+1) for x in positions if x is not None)/len(positions)

