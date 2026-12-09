"""Map raw behavior totals to positive confidence with a unit missing baseline."""
from dataclasses import dataclass
from math import isfinite,log1p
@dataclass(frozen=True)
class Confidence:
    alpha:float=2.0
    logarithmic:bool=False
    def __post_init__(self):
        if not isfinite(self.alpha) or self.alpha<0: raise ValueError('invalid alpha')
    def weight(self,strength): return 1+self.alpha*(log1p(strength) if self.logarithmic else strength)

