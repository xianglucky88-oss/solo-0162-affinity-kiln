"""Immutable factor generations and dimensional validation."""
from dataclasses import dataclass
from math import isfinite
@dataclass(frozen=True)
class Factors:
    users:tuple
    items:tuple
    generation:int=0
    def __post_init__(self):
        object.__setattr__(self, "users", tuple(map(tuple, self.users)))
        object.__setattr__(self, "items", tuple(map(tuple, self.items)))
        if not self.users or not self.items or self.generation<0: raise ValueError('invalid factors')
        k=len(self.users[0])
        if k==0 or any(len(v)!=k or not all(map(isfinite,v)) for v in (*self.users,*self.items)): raise ValueError('invalid factor shape')
    @property
    def rank(self): return len(self.users[0])

