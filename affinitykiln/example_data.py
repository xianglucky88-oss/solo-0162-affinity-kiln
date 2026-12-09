"""Build a tiny interaction history including cold users and repeated positives."""
from .schema import Interaction as I
from .catalog import Catalog
def example():
    users=('ada','bela','cato','dara');items=('amber','basalt','cobalt','dune','ember')
    events=(I('ada','amber',3),I('ada','basalt',1),I('ada','amber',2),I('bela','basalt',4),I('bela','cobalt',2),I('cato','cobalt',4),I('cato','dune',3))
    return Catalog(users,items),events

