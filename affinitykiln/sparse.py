"""Store both physical row access and transposed interaction access."""
from dataclasses import dataclass
from .observations import aggregate
@dataclass(frozen=True)
class Sparse:
    rows:tuple
    columns:tuple
    @classmethod
    def build(cls,catalog,events):
        r=[[] for _ in catalog.users]; c=[[] for _ in catalog.items]
        for (i,j),v in aggregate(catalog,events).items(): r[i].append((j,v));c[j].append((i,v))
        return cls(tuple(map(tuple,r)),tuple(map(tuple,c)))

