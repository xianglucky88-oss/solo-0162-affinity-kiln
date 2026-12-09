"""Tie the learned factor generation to its training identities and policy."""
from dataclasses import dataclass
from math import isfinite
from ..catalog import Catalog
from ..factors import Factors
from ..confidence import Confidence
@dataclass(frozen=True)
class Model:
    catalog:Catalog
    factors:Factors
    confidence:Confidence
    ridge:float
    def __post_init__(self):
        if len(self.catalog.users)!=len(self.factors.users) or len(self.catalog.items)!=len(self.factors.items) or not isfinite(self.ridge) or self.ridge <= 0:raise ValueError('model dimension mismatch')

