"""Interaction records and strictly typed catalog keys."""
from dataclasses import dataclass
from math import isfinite
@dataclass(frozen=True)
class Interaction:
    user:str
    item:str
    strength:float
    site:str=''
    def __post_init__(self):
        if not self.user or not self.item or not isfinite(self.strength) or self.strength<=0: raise ValueError('invalid positive interaction')
        if not isinstance(self.site,str): raise ValueError('invalid site tag')
