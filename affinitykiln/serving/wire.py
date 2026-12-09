"""Round-trip the versioned factor model through portable JSON."""
import json
from ..catalog import Catalog
from ..factors import Factors
from ..confidence import Confidence
from .model import Model
def encode(model):
    return json.dumps({'users':model.catalog.users,'items':model.catalog.items,'uf':model.factors.users,'vf':model.factors.items,'generation':model.factors.generation,'alpha':model.confidence.alpha,'logarithmic':model.confidence.logarithmic,'ridge':model.ridge},allow_nan=False)
def decode(text):
    d=json.loads(text);return Model(Catalog(tuple(d['users']),tuple(d['items'])),Factors(tuple(map(tuple,d['uf'])),tuple(map(tuple,d['vf'])),d['generation']),Confidence(d['alpha'],d['logarithmic']),d['ridge'])

