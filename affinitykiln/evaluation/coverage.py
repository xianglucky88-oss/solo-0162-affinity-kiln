"""Count catalog exposure and mean recommendation overlap across users."""
from itertools import combinations
from math import fsum
def coverage(rankings,catalog):
    sets=[{key for key,_ in row} for row in rankings.values()]; pairs=list(combinations(sets,2))
    return len(set().union(*sets))/len(catalog.items),fsum(len(a&b)/len(a|b) if a|b else 0 for a,b in pairs)/len(pairs) if pairs else 0.0

