"""Run training, retrieval, evaluation, fold-in and round-trip examples."""
from math import isclose
from .catalog import Catalog
from .schema import Interaction as I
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
from .evaluation.holdout import leave_last
from .evaluation.metrics import metrics
from .evaluation.coverage import coverage
from .evaluation.explain import contributions
from .sites import (
    Site, SiteCoordinator, equivalence_report, recheck_batch,
    MissingContributionError, MixedRoundError, EQUIVALENCE_TOLERANCE,
)

def site_joint_demo(rounds=10):
    """Three site partitions must match centralized round-by-round training.

    Layouts of the same canonical behavior table:

    * ``by_site``      - split the events across two stations;
    * ``cross_pair``   - repeated behaviors of one user-item pair land on
                         different stations and must be summed before the
                         unchanged confidence transform;
    * ``empty_site``   - the cross-pair split plus a station with no events.

    A barrier exercise proves that a round publishes only after every
    required site contributes, that stale round tags are rejected, and that
    the published round model re-checks batch scores and tie ordering.
    """
    catalog = Catalog(('ada', 'bela', 'cato', 'dara', 'ellen'),
                      ('amber', 'basalt', 'cobalt', 'dune', 'ember', 'fjord'))
    events = (
        I('ada', 'amber', 3.0), I('ada', 'amber', 2.0),
        I('ada', 'basalt', 1.0),
        I('bela', 'basalt', 4.0), I('bela', 'cobalt', 2.0),
        I('cato', 'cobalt', 4.0), I('cato', 'dune', 3.0),
        I('dara', 'dune', 2.0), I('dara', 'ember', 1.5),
        I('ellen', 'ember', 2.5), I('ellen', 'fjord', 1.0),
        I('ada', 'cobalt', 1.5), I('ada', 'cobalt', 0.5),
    )
    confidence = Confidence(2.0, False)
    ridge, rank, seed = 0.2, 3, 19
    initial = initialize(catalog, rank, seed)

    assignments = {
        'by_site': {
            'north': (0, 1, 2, 3, 4),
            'south': (5, 6, 7, 8, 9, 10, 11, 12),
        },
        'cross_pair': {
            'north': (0, 2, 3, 5, 7, 10, 11),
            'south': (1, 4, 6, 8, 9, 12),
        },
        'empty_site': {
            'north': (0, 2, 3, 5, 7, 10, 11),
            'south': (1, 4, 6, 8, 9, 12),
            'ghost': (),
        },
    }

    def make_sites(assignment):
        return tuple(Site(site_id, tuple(events[index] for index in indexes))
                     for site_id, indexes in assignment.items())

    layouts = {}
    results = {}
    for name, assignment in assignments.items():
        sites = make_sites(assignment)
        report = equivalence_report(
            catalog, sites, events, confidence=confidence, ridge=ridge,
            rounds=rounds, initial=initial, tol=EQUIVALENCE_TOLERANCE)
        per_round = report['per_round']
        layouts[name] = {
            'site_count': len(sites),
            'sites': [{
                'site_id': site.site_id,
                'raw_events_kept_local': len(site.events),
                'coalesced_pairs_reported': site.ledger(catalog).pair_count(),
                'cumulative_strength': site.ledger(catalog).total_strength(),
            } for site in sites],
            'worst_user_abs': max(row['user_max_abs'] for row in per_round),
            'worst_item_abs': max(row['item_max_abs'] for row in per_round),
            'worst_loss_abs': max(row['loss_abs'] for row in per_round),
            'max_abs': report['worst_abs'],
            'within_1e-8': report['ok'],
            'published_round': report['result'].publication.round_number,
            'published_generation': report['result'].publication.generation,
            'published_loss': report['result'].publication.loss,
        }
        assert report['ok'], (name, report['worst_abs'], per_round)
        results[name] = report['result']

    # Barrier protocol: two of three required sites arrive first.
    barrier_sites = make_sites(assignments['empty_site'])
    coordinator = SiteCoordinator(catalog, confidence, ridge, initial, barrier_sites)
    ticket = coordinator.begin_round()
    coordinator.submit(coordinator.site('north').contribute(ticket))
    coordinator.submit(coordinator.site('south').contribute(ticket))
    barrier = {
        'missing_after_two_sites': None,
        'publication_before_quorum': coordinator.publication,
    }
    try:
        coordinator.complete_round()
    except MissingContributionError as exc:
        barrier['missing_after_two_sites'] = list(exc.missing)
    assert barrier['missing_after_two_sites'] == ['ghost']
    assert coordinator.publication is None
    stale_contribution = coordinator.site('north').contribute(ticket)
    coordinator.submit(coordinator.site('ghost').contribute(ticket))
    first_record = coordinator.complete_round()
    second_ticket = coordinator.begin_round()
    mixed_round_rejected = False
    try:
        coordinator.submit(stale_contribution)
    except MixedRoundError:
        mixed_round_rejected = True
    assert mixed_round_rejected
    for site in barrier_sites:
        coordinator.submit(site.contribute(second_ticket))
    second_record = coordinator.complete_round()
    barrier_publication = coordinator.publish()
    barrier.update({
        'late_required_site': 'ghost',
        'first_completed_round': first_record.round_number,
        'mixed_round_rejected': mixed_round_rejected,
        'second_completed_round': second_record.round_number,
        'published_round': barrier_publication.round_number,
        'published_generation': barrier_publication.generation,
        'published_loss': barrier_publication.loss,
        'same_round_binding': (
            barrier_publication.model.factors.generation
            == barrier_publication.generation == second_record.generation
            and barrier_publication.loss == second_record.loss),
    })
    assert barrier['same_round_binding']

    # The existing batch entry re-checks scores and tie ordering with the
    # final round model of the cross-site split layout.
    publication = results['cross_pair'].publication
    requests = (
        Request('ada-top', 'ada', 3, ('amber',)),
        Request('bela-masked', 'bela', 2, ('basalt', 'cobalt')),
        Request('ellen-candidates', 'ellen', 3, (), ('amber', 'dune', 'fjord')),
    )
    produced = recheck_batch(publication, requests)
    batch_summary = {
        request.key: [[item, score] for item, score in produced[request.key]]
        for request in requests
    }
    return {
        'catalog_users': list(catalog.users),
        'catalog_items': list(catalog.items),
        'confidence': {'alpha': confidence.alpha,
                       'logarithmic': confidence.logarithmic},
        'ridge': ridge, 'rank': rank, 'seed': seed, 'rounds': rounds,
        'tolerance': EQUIVALENCE_TOLERANCE,
        'layouts': layouts,
        'all_within_tol': all(layout['within_1e-8']
                              for layout in layouts.values()),
        'barrier': barrier,
        'batch_recheck': {
            'ok': True,
            'model_round': publication.round_number,
            'model_generation': publication.generation,
            'loss_same_round': publication.loss,
            'rankings': batch_summary,
        },
    }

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
    yield 'site joint training',site_joint_demo()

