"""Coalesce repeated interaction strengths before weighting."""
from math import fsum
def aggregate(catalog,events):
    users,items=catalog.indexes(); grouped={}
    for e in events:
        if e.user not in users or e.item not in items: raise ValueError('unknown identity')
        grouped.setdefault((users[e.user],items[e.item]),[]).append(e.strength)
    return {key:fsum(values) for key,values in sorted(grouped.items())}

