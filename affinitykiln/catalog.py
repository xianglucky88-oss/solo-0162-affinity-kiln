"""Stable ordinal assignment for users and items including cold entities."""
from dataclasses import dataclass
@dataclass(frozen=True)
class Catalog:
    users:tuple[str,...]
    items:tuple[str,...]
    def __post_init__(self):
        object.__setattr__(self, "users", tuple(self.users))
        object.__setattr__(self, "items", tuple(self.items))
        for keys in (self.users,self.items):
            if not keys or len(set(keys))!=len(keys) or any(not isinstance(k,str) or not k for k in keys): raise ValueError('invalid catalog')
    def indexes(self): return {u:i for i,u in enumerate(self.users)},{v:j for j,v in enumerate(self.items)}

