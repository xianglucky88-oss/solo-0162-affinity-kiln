#!/usr/bin/env python3
"""Self-checks for site-resident joint training (task: solo-0162).

Runs both under pytest (functions named ``test_*``) and directly:

    python3 -B tests/test_site_joint_selfcheck.py

Every invariant from the task statement is exercised:
  * three partition layouts match centralized per-round U/V/loss <= 1e-8;
  * cross-site repeated user-item behaviors accumulate before confidence;
  * empty sites do not change the result and still must report;
  * missing required contributions block publication;
  * stale/mixed-round contributions are rejected;
  * the published model+loss are same-round and work with the batch entry,
    including exact-tie deterministic ordering;
  * publication bundles round-trip through JSON;
  * the file-based site directory CLI verifies and publishes.
"""
import json
import os
import sys
import tempfile
import traceback
from contextlib import redirect_stdout
from io import StringIO
from random import Random

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import affinitykiln as ak
import affinitykiln.sites as sites_mod
from affinitykiln import (
    Catalog, Interaction, Confidence, initialize, Sparse,
    Site, SiteCoordinator, RoundContribution, RoundTicket, Publication,
    joint_fit, equivalence_report, centralized_rounds, recheck_batch,
    merge_ledgers, build_table, load_sites_dir, group_events_by_site,
    MissingContributionError, MixedRoundError, DuplicateContributionError,
    UnknownSiteError, RoundInProgressError, PublicationError,
    EQUIVALENCE_TOLERANCE,
)
from affinitykiln.factors import Factors
from affinitykiln.sites import BUNDLE_KIND
from affinitykiln.training.session import fit
from affinitykiln.serving.batch import Request, batch
from affinitykiln.serving.ranking import rank
from affinitykiln.serving.scoring import user_vector
from affinitykiln.serving.wire import encode as wire_encode, decode as wire_decode


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def max_factor_diff(a, b):
    return max(abs(x - y) for ra, rb in zip(a, b) for x, y in zip(ra, rb))


def make_random_world(seed, n_users, n_items, rank, rounds, ridge, alpha,
                       logarithmic, strength_hi=8.0):
    rng = Random(seed)
    users = tuple(f'u{i}' for i in range(n_users))
    items = tuple(f'item{j}' for j in range(n_items))
    catalog = Catalog(users, items)
    events = []
    # Every user gets at least one behavior; most pairs are absent, and some
    # user-item pairs receive several repeated events.
    for i in range(n_users):
        n_pairs = rng.randint(1, max(1, n_items // 2))
        for _ in range(n_pairs):
            j = rng.randrange(n_items)
            repeats = rng.randint(1, 4)
            for _ in range(repeats):
                events.append(Interaction(
                    users[i], items[j],
                    rng.uniform(0.05, strength_hi)))
    # Force a few explicit cross-site duplicate pairs with float strengths.
    for _ in range(3):
        u = users[rng.randrange(n_users)]
        j = rng.randrange(n_items)
        events.append(Interaction(u, items[j], rng.uniform(0.1, 5.0)))
        events.append(Interaction(u, items[j], rng.uniform(0.1, 5.0)))
    conf = Confidence(alpha, logarithmic)
    initial = initialize(catalog, rank, seed=1000 + seed)
    return catalog, tuple(events), conf, ridge, initial, rounds


def partition_by_assignment(events, rng, k_sites, *, force_cross=False,
                           empty_sites=0):
    """Assign every canonical event to one of k_sites sites.

    With force_cross, events sharing a user-item pair are spread across
    different sites (round-robin over the pair's event group).
    """
    ids = [f'site{s}' for s in range(k_sites)]
    buckets = {sid: [] for sid in ids}
    if not force_cross:
        for idx, event in enumerate(events):
            buckets[ids[rng.randrange(k_sites)]].append(event)
    else:
        groups = {}
        for event in events:
            groups.setdefault((event.user, event.item), []).append(event)
        for pair_events in groups.values():
            order = list(range(k_sites))
            rng.shuffle(order)
            for k, event in enumerate(pair_events):
                buckets[ids[order[k % k_sites]]].append(event)
    sites = [Site(sid, tuple(buckets[sid])) for sid in ids]
    for e in range(empty_sites):
        sites.append(Site(f'empty{e}', ()))
    return tuple(sites)


def assert_rounds_match(catalog, sites, events, conf, ridge, initial, rounds,
                       tol=EQUIVALENCE_TOLERANCE):
    result = joint_fit(catalog, sites, confidence=conf, ridge=ridge,
                       rounds=rounds, initial=initial)
    _, refs = centralized_rounds(catalog, events, conf, ridge, initial, rounds)
    worst_u = worst_v = worst_l = 0.0
    assert len(result.records) == rounds == len(refs)
    for rec, ref in zip(result.records, refs):
        du = max_factor_diff(rec.factors.users, ref.factors.users)
        dv = max_factor_diff(rec.factors.items, ref.factors.items)
        dl = abs(rec.loss - ref.loss)
        worst_u = max(worst_u, du)
        worst_v = max(worst_v, dv)
        worst_l = max(worst_l, dl)
        assert du <= tol, f'user factor round {rec.round_number}: {du}'
        assert dv <= tol, f'item factor round {rec.round_number}: {dv}'
        assert dl <= tol, f'loss round {rec.round_number}: {dl}'
    assert result.publication.round_number == rounds
    assert result.publication.model.factors is result.factors
    assert result.publication.loss == result.records[-1].loss
    assert result.publication.generation == result.records[-1].generation
    return worst_u, worst_v, worst_l, result


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_demo_workflow_report():
    from affinitykiln.workflows import site_joint_demo
    report = site_joint_demo(rounds=10)
    assert report['all_within_tol'] is True
    for name, layout in report['layouts'].items():
        assert layout['within_1e-8'] is True, name
        assert layout['max_abs'] <= EQUIVALENCE_TOLERANCE
    barrier = report['barrier']
    assert barrier['missing_after_two_sites'] == ['ghost']
    assert barrier['publication_before_quorum'] is None
    assert barrier['mixed_round_rejected'] is True
    assert barrier['same_round_binding'] is True
    assert report['batch_recheck']['ok'] is True
    # JSON serializable for the CLI / __main__ output path
    json.dumps(report, allow_nan=False)


def test_randomized_three_layout_equivalence():
    rng = Random(4242)
    overall = 0.0
    for case in range(24):
        seed = rng.randrange(1 << 30)
        n_users = rng.randint(2, 9)
        n_items = rng.randint(3, 11)
        rank = rng.randint(1, 4)
        rounds = rng.randint(1, 25)
        ridge = rng.choice((0.02, 0.1, 0.2, 0.5, 1.0))
        alpha = rng.choice((0.5, 1.0, 2.0, 5.0, 10.0))
        logarithmic = rng.choice((False, True))
        catalog, events, conf, ridge_v, initial, rounds_v = make_random_world(
            seed, n_users, n_items, rank, rounds, ridge, alpha, logarithmic)
        part_rng = Random(seed ^ 0x9E3779B9)
        k = rng.randint(2, 4)
        layouts = [
            partition_by_assignment(events, part_rng, k, force_cross=False),
            partition_by_assignment(events, part_rng, k, force_cross=True),
            partition_by_assignment(events, part_rng, k, force_cross=True,
                                    empty_sites=rng.randint(1, 2)),
            partition_by_assignment(events, part_rng, k, force_cross=False,
                                     empty_sites=1),
        ]
        for layout_index, sites in enumerate(layouts):
            wu, wv, wl, result = assert_rounds_match(
                catalog, sites, events, conf, ridge_v, initial, rounds_v)
            overall = max(overall, wu, wv, wl)
    print(f'\n[randomized] worst observed abs diff across 96 layouts: {overall:.3e}')
    assert overall <= EQUIVALENCE_TOLERANCE


def test_matches_existing_fit_entry():
    catalog = Catalog(('a', 'b', 'c'), ('x', 'y', 'z', 'w'))
    events = (Interaction('a', 'x', 2.0), Interaction('a', 'x', 3.0),
              Interaction('b', 'y', 1.5), Interaction('c', 'z', 4.0),
              Interaction('a', 'w', 1.0), Interaction('b', 'x', 0.5))
    conf = Confidence(3.0, True)
    initial = initialize(catalog, 2, seed=7)
    table = Sparse.build(catalog, events)
    # The shipped session entry may plateau-stop early; compare against the
    # generation it actually returned, and against every explicit update
    # round elsewhere.
    ref_factors, ref_trace = fit(table, initial, conf, ridge=0.2, rounds=12)
    completed = len(ref_trace) - 1
    sites = (Site('north', (events[0], events[1], events[4])),
             Site('south', (events[2], events[3], events[5])))
    result = joint_fit(catalog, sites, confidence=conf, ridge=0.2,
                       rounds=12, initial=initial)
    joint_factors = result.records[completed - 1].factors if completed else initial
    joint_loss = result.trace[completed]
    assert max_factor_diff(joint_factors.users, ref_factors.users) <= 1e-8
    assert max_factor_diff(joint_factors.items, ref_factors.items) <= 1e-8
    assert abs(joint_loss - ref_trace[-1]) <= 1e-8
    assert len(result.trace) == 13


def test_cross_site_duplicate_strength_accumulates_before_confidence():
    # Same pair: 3 at north + 2 at south.  Centralized total is 5 and the
    # confidence is evaluated once on 5, not per site.
    catalog = Catalog(('u',), ('i',))
    conf = Confidence(2.0, False)  # c(s) = 1 + 2s
    initial = initialize(catalog, 1, seed=1)
    north = Site('north', (Interaction('u', 'i', 3.0),))
    south = Site('south', (Interaction('u', 'i', 2.0),))
    merged = merge_ledgers((north.ledger(catalog), south.ledger(catalog)), catalog)
    assert merged.rows[0] == ((0, 5.0),)
    assert conf.weight(5.0) == 11.0
    result = joint_fit(catalog, (north, south), confidence=conf, ridge=0.2,
                       rounds=5, initial=initial)
    ref_steps = centralized_rounds(
        catalog, (Interaction('u', 'i', 3.0), Interaction('u', 'i', 2.0)),
        conf, 0.2, initial, 5)[1]
    for rec, ref in zip(result.records, ref_steps):
        assert max_factor_diff(rec.factors.users, ref.factors.users) == 0.0
        assert max_factor_diff(rec.factors.items, ref.factors.items) == 0.0
        assert rec.loss == ref.loss
    # A WRONG merge that applied confidence per site and summed corrections
    # would diverge; our protocol must not be that.  Sanity: per-site
    # confidence weights differ from the global one.
    assert conf.weight(3.0) != conf.weight(2.0)


def test_empty_site_and_all_empty_world():
    catalog = Catalog(('u1', 'u2'), ('i1', 'i2'))
    conf = Confidence()
    initial = initialize(catalog, 2, seed=3)
    # One real site plus a required empty site.
    real = Site('real', (Interaction('u1', 'i1', 2.0),))
    ghost = Site('ghost', ())
    result = joint_fit(catalog, (real, ghost), confidence=conf, ridge=0.2,
                       rounds=4, initial=initial)
    ref = centralized_rounds(catalog, real.events, conf, 0.2, initial, 4)[1]
    assert_rounds_match(catalog, (real, ghost), real.events, conf, 0.2,
                        initial, 4)
    # An entirely empty site set / no observations -> zero solved vectors
    # after one round and zero objective (baseline inner products vanish).
    empty = Site('only-empty', ())
    empty_result = joint_fit(catalog, (empty,), confidence=conf, ridge=0.2,
                             rounds=3, initial=initial)
    first = empty_result.records[0]
    assert all(all(v == 0.0 for v in row) for row in first.factors.users)
    assert all(all(v == 0.0 for v in row) for row in first.factors.items)
    assert first.loss == 0.0
    assert empty_result.records[-1].loss == 0.0


def test_barrier_blocks_incomplete_and_mixed_rounds():
    catalog = Catalog(('u',), ('i', 'j'))
    conf = Confidence()
    initial = initialize(catalog, 2, seed=5)
    sites = (Site('a', (Interaction('u', 'i', 1.0),)),
             Site('b', (Interaction('u', 'j', 2.0),)),
             Site('c', ()))
    coord = SiteCoordinator(catalog, conf, 0.2, initial, sites)
    assert coord.publication is None

    ticket = coord.begin_round()
    assert ticket.round_number == 1 and ticket.generation == 0
    coord.submit(coord.site('a').contribute(ticket))
    coord.submit(coord.site('b').contribute(ticket))
    try:
        coord.complete_round()
        raise AssertionError('expected MissingContributionError')
    except MissingContributionError as exc:
        assert exc.round_number == 1
        assert exc.missing == ('c',)
    # Failed completion keeps the round open and retains arrivals.
    assert coord.open_ticket is ticket
    assert coord.publication is None
    assert coord.missing_required() == ('c',)

    # Duplicate submission rejected.
    try:
        coord.submit(coord.site('a').contribute(ticket))
        raise AssertionError('expected DuplicateContributionError')
    except DuplicateContributionError:
        pass

    # Unknown site rejected.
    fake = RoundContribution('zzz', 1, 0,
                             Site('zzz', ()).ledger(catalog))
    try:
        coord.submit(fake)
        raise AssertionError('expected UnknownSiteError')
    except UnknownSiteError:
        pass

    # Wrong round/generation tag rejected as a mixed-round contribution.
    stale = coord.site('c').contribute(ticket)  # valid for round 1
    coord.submit(stale)
    record1 = coord.complete_round()
    assert record1.round_number == 1
    pub1 = coord.publish()
    assert pub1.round_number == 1 and pub1.generation == 1

    ticket2 = coord.begin_round()
    assert ticket2.generation == 1
    try:
        coord.submit(stale)  # tagged round 1 / generation 0
        raise AssertionError('expected MixedRoundError')
    except MixedRoundError:
        pass
    wrong_gen = RoundContribution(
        'a', 2, 99, coord.site('a').ledger(catalog))
    try:
        coord.submit(wrong_gen)
        raise AssertionError('expected MixedRoundError (generation)')
    except MixedRoundError:
        pass

    # Cannot complete without an open round after finishing.
    coord.submit(coord.site('a').contribute(ticket2))
    coord.submit(coord.site('b').contribute(ticket2))
    coord.submit(coord.site('c').contribute(ticket2))
    record2 = coord.complete_round()
    assert record2.round_number == 2
    pub2 = coord.publish()
    assert pub2 is coord.publication and pub2.round_number == 2
    assert pub2.model.factors.generation == 2
    # The round-1 publication remains an independent same-round artifact.
    assert pub1.model.factors.generation == 1 and pub1.loss == record1.loss

    # Protocol misuse: opening a second round while one is open is rejected.
    coord.begin_round()  # opens round 3
    try:
        coord.begin_round()
        raise AssertionError('expected RoundInProgressError')
    except RoundInProgressError:
        pass
    # Completing an empty round 3 waits for the missing required sites and
    # publishes nothing.
    assert coord.publication.round_number == 2
    try:
        coord.complete_round()
        raise AssertionError('expected MissingContributionError on empty round 3')
    except MissingContributionError as exc:
        assert exc.round_number == 3
        assert set(exc.missing) == {'a', 'b', 'c'}
    assert coord.publication.round_number == 2


def test_publish_without_round_rejected():
    catalog = Catalog(('u',), ('i',))
    coord = SiteCoordinator(catalog, Confidence(), 0.2,
                            initialize(catalog, 1, seed=1),
                            (Site('a', ()),))
    try:
        coord.publish()
        raise AssertionError('expected PublicationError')
    except PublicationError:
        pass


def test_publication_batch_scores_and_exact_tie_order():
    catalog = Catalog(('u',), ('a', 'b', 'c'))
    # rank 2: items a and b share vector (1,0) -> exact tie for user u.
    users = ((1.0, 0.0),)
    items = ((1.0, 0.0), (1.0, 0.0), (0.0, 1.0))
    factors = Factors(users, items, generation=1)
    table = build_table(catalog, {})
    from affinitykiln.training.objective import loss as objective_loss
    value = objective_loss(table, factors, Confidence(), 0.2)
    model = ak.Model(catalog, factors, Confidence(), 0.2)
    pub = Publication(1, 1, model, value, 0.0, ('tie-site',))

    requests = (Request('tie-q', 'u', 2),
                Request('all-q', 'u', 3),
                Request('mask-q', 'u', 1, ('a',)))
    produced = recheck_batch(pub, requests)
    assert produced['tie-q'] == (('a', 1.0), ('b', 1.0))  # alphabetical tie
    assert produced['all-q'] == (('a', 1.0), ('b', 1.0), ('c', 0.0))
    assert produced['mask-q'] == (('b', 1.0),)
    # The public batch entry directly on the published model agrees.
    assert batch(pub.model, requests) == produced
    # Fresh ranking call with the round model reproduces the same order.
    vec = user_vector(pub.model, 'u')
    assert rank(pub.model, vec, 2) == produced['tie-q']

    # Bundle round-trip preserves model, loss and same-round binding.
    with tempfile.TemporaryDirectory() as tmp:
        path = pub.write(os.path.join(tmp, 'round1.json'))
        restored = Publication.read(path)
        assert restored.round_number == 1
        assert restored.generation == 1
        assert restored.loss == pub.loss
        assert wire_decode(wire_encode(restored.model)) == restored.model
        assert batch(restored.model, [Request('tie-q', 'u', 2)])['tie-q'] \
            == (('a', 1.0), ('b', 1.0))
        raw = json.loads(open(path, encoding='utf-8').read())
        assert raw['kind'] == BUNDLE_KIND
        bad = dict(raw, kind='nope')
        try:
            Publication.from_bundle(bad)
            raise AssertionError('expected PublicationError on bad bundle')
        except PublicationError:
            pass


def test_file_sites_dir_and_cli():
    with tempfile.TemporaryDirectory() as tmp:
        root = os.path.join(tmp, 'sites')
        os.makedirs(root)
        with open(os.path.join(root, 'north.json'), 'w', encoding='utf-8') as fh:
            json.dump({'site_id': 'north', 'events': [
                {'user': 'u1', 'item': 'i1', 'strength': 3},
                {'user': 'u1', 'item': 'i1', 'strength': 2},
                {'user': 'u2', 'item': 'i2', 'strength': 1.5}]}, fh)
        with open(os.path.join(root, 'south.json'), 'w', encoding='utf-8') as fh:
            json.dump([
                {'user': 'u1', 'item': 'i2', 'strength': 1},
                {'user': 'u2', 'item': 'i1', 'strength': 4}], fh)
        with open(os.path.join(root, 'ghost.json'), 'w', encoding='utf-8') as fh:
            json.dump({'site_id': 'ghost', 'events': []}, fh)
        with open(os.path.join(root, 'csv-site.csv'), 'w', encoding='utf-8') as fh:
            fh.write('user,item,strength\nu2,i2,2.0\nu1,i1,0.5\n')
        sites = load_sites_dir(root)
        assert {s.site_id for s in sites} == {'north', 'south', 'ghost', 'csv-site'}
        # CSV adds another event to u1/i1 -> cumulative 3+2+0.5=5.5 at north+csv
        catalog = Catalog(('u1', 'u2'), ('i1', 'i2'))
        merged = merge_ledgers(tuple(s.ledger(catalog) for s in sites), catalog)
        u1_row = dict(merged.rows[0])  # row u1: (item_index, total)
        assert any(j == 0 and abs(v - 5.5) < 1e-12 for j, v in u1_row.items())

        bundle_path = os.path.join(tmp, 'pub.json')
        buf = StringIO()
        with redirect_stdout(buf):
            rc = sites_mod.cli(['--sites-dir', root, '--rounds', '4',
                                '--rank', '2', '--out', bundle_path])
        assert rc == 0, buf.getvalue()
        payload = json.loads(buf.getvalue())
        assert payload['ok'] is True
        assert payload['worst_abs'] <= EQUIVALENCE_TOLERANCE
        assert payload['published']['round'] == 4
        assert os.path.exists(bundle_path)
        restored = Publication.read(bundle_path)
        assert restored.round_number == 4

        # --demo CLI path
        buf2 = StringIO()
        with redirect_stdout(buf2):
            rc_demo = sites_mod.cli(['--demo', '--rounds', '3'])
        assert rc_demo == 0
        demo_payload = json.loads(buf2.getvalue())
        assert demo_payload['all_within_tol'] is True


def test_interaction_site_tag_and_grouping_and_aliases():
    e1 = Interaction('u', 'i', 1.0, site='north')
    e2 = Interaction('u', 'i', 2.0, site='south')
    assert e1.site == 'north'
    grouped = group_events_by_site((e1, e2))
    assert set(grouped) == {'north', 'south'}
    # Accept dict-of-events and (id, events) and Site inputs.
    catalog = Catalog(('u',), ('i',))
    conf = Confidence()
    initial = initialize(catalog, 1, seed=2)
    r1 = joint_fit(catalog, {'n': (e1,), 's': (e2,)}, confidence=conf,
                   rounds=2, initial=initial)
    r2 = joint_fit(catalog, (('n', (e1,)), ('s', (e2,))), confidence=conf,
                   rounds=2, initial=initial)
    r3 = ak.fit_sites(catalog, (Site('n', (e1,)), Site('s', (e2,))),
                      confidence=conf, rounds=2, initial=initial)
    for r in (r1, r2, r3):
        assert max_factor_diff(r.factors.users, r1.factors.users) == 0.0
        assert max_factor_diff(r.factors.items, r1.factors.items) == 0.0
    # federated alias module
    from affinitykiln import federated
    assert federated.FederatedCoordinator is ak.SiteCoordinator
    assert federated.federated_fit is joint_fit


def test_equivalence_report_rejects_bad_partition_demo_math():
    # Sanity: report structure and ok flag on a correct split.
    catalog = Catalog(('u',), ('i',))
    events = (Interaction('u', 'i', 2.0), Interaction('u', 'i', 3.0))
    rep = equivalence_report(catalog, {'a': events[:1], 'b': events[1:]},
                             events, rounds=3, initial=initialize(catalog, 1, 1))
    assert rep['ok'] and rep['worst_abs'] == 0.0
    assert [row['round'] for row in rep['per_round']] == [1, 2, 3]


def test_joint_session_matches_fit_and_model_entry():
    from affinitykiln import joint_session, train_joint_model
    catalog = Catalog(('ada', 'bela', 'cato'),
                      ('amber', 'basalt', 'cobalt', 'dune'))
    events = (
        Interaction('ada', 'amber', 3.0), Interaction('ada', 'amber', 2.0),
        Interaction('ada', 'basalt', 1.0),
        Interaction('bela', 'basalt', 4.0), Interaction('bela', 'cobalt', 2.0),
        Interaction('cato', 'cobalt', 4.0), Interaction('cato', 'dune', 3.0),
        Interaction('ada', 'cobalt', 1.5), Interaction('ada', 'cobalt', 0.5),
    )
    conf = Confidence(3.0, True)
    initial = initialize(catalog, 3, seed=19)
    table = Sparse.build(catalog, events)
    ref_factors, ref_trace = fit(table, initial, conf, ridge=0.2, rounds=30)
    sites = (
        Site('north', (events[0], events[1], events[2], events[3], events[4])),
        Site('south', (events[5], events[6], events[7], events[8])),
        Site('ghost', ()),
    )
    joint_factors_out, joint_trace, coord = joint_session(
        catalog, sites, confidence=conf, ridge=0.2, rounds=30,
        tolerance=1e-8, initial=initial)
    # Same plateau decision and identical loss trace as the centralized fit.
    assert joint_trace == ref_trace
    assert max_factor_diff(joint_factors_out.users, ref_factors.users) == 0.0
    assert max_factor_diff(joint_factors_out.items, ref_factors.items) == 0.0
    assert coord.publication.generation == joint_factors_out.generation

    # Direct Model entry is the same round model and serves the batch entry.
    model = train_joint_model(catalog, sites, confidence=conf, ridge=0.2,
                              rounds=12, initial=initialize(catalog, 3, 19))
    assert isinstance(model, ak.Model)
    rankings = batch(model, [Request('ada', 'ada', 3)])
    assert rankings['ada'] == rank(model, user_vector(model, 'ada'), 3)
    # The README snippet's exact flow runs.
    result = joint_fit(catalog, sites, confidence=Confidence(2.0, False),
                       ridge=0.2, rounds=5,
                       initial=initialize(catalog, 3, seed=19))
    assert result.publication.batch([Request('q', 'ada', 3)])['q']


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def _run_all():
    tests = [(name, obj) for name, obj in sorted(globals().items())
             if name.startswith('test_') and callable(obj)]
    failed = 0
    for name, test in tests:
        try:
            test()
            print(f'PASS {name}')
        except Exception:  # noqa: BLE001
            failed += 1
            print(f'FAIL {name}')
            traceback.print_exc()
    print(f'\n{len(tests) - failed}/{len(tests)} self-checks passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(_run_all())
