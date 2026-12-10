"""Run training, retrieval, evaluation, fold-in and round-trip examples."""
from math import isclose
from random import Random
from .example_data import example
from .sparse import Sparse
from .confidence import Confidence
from .initialize import initialize
from .training.session import fit
from .training.round import update
from .training.iterative import bounded_round
from .training.objective import loss
from .evaluation.reference import dense_loss
from .serving.model import Model
from .serving.fold_in import fold_in
from .serving.ranking import rank
from .serving.scoring import user_vector
from .serving.batch import Request,batch
from .serving.wire import encode,decode
from .serving.gaussian import (
    Shard,fold_in_posterior,sample_factors,deliver,entry_frequency,
)
from .evaluation.holdout import leave_last
from .evaluation.metrics import metrics
from .evaluation.coverage import coverage
from .evaluation.explain import contributions

def run():
    catalog,events=example();data=Sparse.build(catalog,events);conf=Confidence(3,True);initial=initialize(catalog,3)
    assert isclose(loss(data,initial,conf,.2),dense_loss(data,initial,conf,.2));yield 'sparse objective',loss(data,initial,conf,.2)
    iterative, objective, users, items = bounded_round(data, initial, conf, .2, steps=15)
    assert all(row.converged for row in (*users, *items))
    yield 'iterative normal equations', (objective, max(row.residual for row in (*users, *items)))
    one=update(data,initial,conf,.2);assert one.residual<1e-9;yield 'normal equation residual',one.residual
    factors,trace=fit(data,initial,conf,rounds=30);assert all(a>=b-1e-10 for a,b in zip(trace,trace[1:]));m=Model(catalog,factors,conf,.2);yield 'training trajectory',trace
    assert not any(factors.users[-1]);yield 'cold empty user',factors.users[-1]
    vector=fold_in(m,[('amber',5),('basalt',1)]);assert all(isclose(a,b,abs_tol=.03) for a,b in zip(vector,factors.users[0]));yield 'new user fold-in',vector
    result=batch(m,[Request('second','bela',2,('basalt','cobalt')),Request('first','ada',2,('amber','basalt'),('cobalt','dune'))]);assert {r[0] for r in result['first']}=={'cobalt','dune'};yield 'masked batch',result
    assert decode(encode(m))==m;yield 'version binding',m.factors.generation
    train,held=leave_last(events);s=Sparse.build(catalog,train);f,_=fit(s,initial,conf);held_model=Model(catalog,f,conf,.2);rankings={u:rank(held_model,user_vector(held_model,u),3,[e.item for e in train if e.user==u]) for u in held};yield 'holdout rank metrics',metrics(rankings,held)
    yield 'catalog coverage',coverage(result,catalog)
    yield 'contribution diagnostics',contributions(m,'ada',[('amber',5),('basalt',1)])
    posterior=fold_in_posterior(m,[('amber',5),('basalt',1)])
    assert all(isclose(a,b,abs_tol=1e-12) for a,b in zip(posterior.mean,fold_in(m,[('amber',5),('basalt',1)])))
    rng=Random(20261209);normals={f'draw-{i:02d}':tuple(rng.gauss(0,1) for _ in range(m.factors.rank)) for i in range(12)}
    draws=sample_factors(posterior,normals)
    shards=(Shard('left',('amber','basalt')),Shard('right',('cobalt','dune','ember')))
    delivery=deliver(m,[('amber',5),('basalt',1)],normals,shards,2,excluded=('amber',))
    assert delivery.status.ok and delivery.frequencies.draws==len(draws)
    assert all(abs(entry_frequency(delivery.frequencies,key)-delivery.frequencies.counts[key]/12)<=1e-15 for key in delivery.eligible)
    assert all(next(d.draw_id for d in delivery.deliveries if d.draw_id==did) for did in normals)
    yield 'gaussian fold-in delivery',{
        'generation':posterior.generation,
        'mean':list(posterior.mean),
        'covariance':[list(row) for row in posterior.covariance],
        'frequencies':{key:delivery.frequencies.frequencies[key] for key in delivery.eligible},
        'first_draw':[list(delivery.deliveries[0].factor),[[k,v] for k,v in delivery.deliveries[0].ranking]],
    }

