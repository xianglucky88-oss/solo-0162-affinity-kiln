"""Seed factors reproducibly with centered small random values."""
from random import Random
from .factors import Factors
def initialize(catalog,rank,seed=19):
    if rank<1: raise ValueError('invalid rank')
    rng=Random(seed)
    draw=lambda n:tuple(tuple(rng.uniform(-0.1,0.1) for _ in range(rank)) for _ in range(n))
    return Factors(draw(len(catalog.users)),draw(len(catalog.items)))

