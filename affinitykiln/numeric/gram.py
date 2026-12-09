"""Form the shared Gram matrix across the complete opposite factor table."""
from math import fsum
def gram(vectors):
    k=len(vectors[0]); return tuple(tuple(fsum(v[i]*v[j] for v in vectors) for j in range(k)) for i in range(k))

