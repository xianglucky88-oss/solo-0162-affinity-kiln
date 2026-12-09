"""Dispatch recommendations by query ID while preserving each exclusion mask."""
from dataclasses import dataclass
from .scoring import user_vector
from .ranking import rank
@dataclass(frozen=True)
class Request:
    key:str
    user:str
    count:int
    excluded:tuple=()
    available:tuple|None=None

def batch(model,requests):
    output={}
    for r in requests:
        if r.key in output:raise ValueError('duplicate request')
        output[r.key]=rank(model,user_vector(model,r.user),r.count,r.excluded,r.available)
    return output

