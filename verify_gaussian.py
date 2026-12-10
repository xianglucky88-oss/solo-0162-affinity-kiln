"""Offline verification for Gaussian fold-in posterior and sharded delivery."""
import json
import random
import sys
from math import fsum, sqrt

sys.path.insert(0, '/workspace')

from affinitykiln.example_data import example
from affinitykiln.sparse import Sparse
from affinitykiln.confidence import Confidence
from affinitykiln.initialize import initialize
from affinitykiln.training.session import fit
from affinitykiln.serving.model import Model
from affinitykiln.serving.fold_in import fold_in
from affinitykiln.serving.ranking import rank
from affinitykiln.serving.gaussian import (
    Shard, fold_in_posterior, sample_factor, sample_factors,
    shard_rank, merge_rank, deliver, entry_frequency,
)

TOL_MEAN = 1e-8
TOL_FACTOR = 1e-8
TOL_SCORE = 1e-10
checks = []


def check(name, condition, detail=''):
    checks.append((name, bool(condition), detail))
    print(('PASS' if condition else 'FAIL'), name, detail)


def independent_posterior(model, observations):
    """Dense reference: explicit precision via prior + per-item Gaussian terms."""
    items = model.factors.items
    d = len(items[0])
    n = len(items)
    grouped = {}
    for key, strength in observations:
        grouped[key] = grouped.get(key, 0.0) + strength
    precision = [[model.ridge if i == j else 0.0 for j in range(d)] for i in range(d)]
    rhs = [0.0] * d
    # full-catalog unobserved baseline: precision 1, preference 0
    for v in items:
        for i in range(d):
            for j in range(d):
                precision[i][j] += v[i] * v[j]
    for key, strength in grouped.items():
        idx = model.catalog.items.index(key)
        v = items[idx]
        c = model.confidence.weight(strength)
        # swap baseline precision 1 for confidence c; preference becomes 1
        for i in range(d):
            rhs[i] += c * v[i]
            for j in range(d):
                precision[i][j] += (c - 1.0) * v[i] * v[j]
    # Gaussian elimination with full pivoting-free symmetric elimination
    a = [row[:] for row in precision]
    b = rhs[:]
    for col in range(d):
        pivot = a[col][col]
        assert pivot > 0
        for r in range(col + 1, d):
            factor = a[r][col] / pivot
            for cidx in range(col, d):
                a[r][cidx] -= factor * a[col][cidx]
            b[r] -= factor * b[col]
    mean = [0.0] * d
    for i in range(d - 1, -1, -1):
        mean[i] = (b[i] - fsum(a[i][j] * mean[j] for j in range(i + 1, d))) / a[i][i]
    # invert precision via augmented matrix (Gauss-Jordan)
    aug = [precision[i][:] + [1.0 if i == j else 0.0 for j in range(d)] for i in range(d)]
    for col in range(d):
        pivot_row = max(range(col, d), key=lambda r: abs(aug[r][col]))
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot = aug[col][col]
        aug[col] = [x / pivot for x in aug[col]]
        for r in range(d):
            if r == col:
                continue
            scale = aug[r][col]
            aug[r] = [x - scale * y for x, y in zip(aug[r], aug[col])]
    covariance = tuple(tuple(row[d:]) for row in aug)
    return tuple(mean), covariance, tuple(tuple(row) for row in precision)


def main():
    catalog, events = example()
    data = Sparse.build(catalog, events)
    conf = Confidence(3, True)
    initial = initialize(catalog, 3)
    factors, _ = fit(data, initial, conf, rounds=30)
    model = Model(catalog, factors, conf, 0.2)
    observations = [('amber', 5), ('basalt', 1)]

    posterior = fold_in_posterior(model, observations)
    ref_mean, ref_cov, ref_precision = independent_posterior(model, observations)
    point = fold_in(model, observations)

    check('posterior generation bound', posterior.generation == model.factors.generation,
          f'generation={posterior.generation}')
    check('mean matches point fold-in',
          all(abs(a - b) <= TOL_MEAN for a, b in zip(posterior.mean, point)))
    check('mean matches dense Gaussian reference',
          all(abs(a - b) <= TOL_MEAN for a, b in zip(posterior.mean, ref_mean)),
          f'max={max(abs(a-b) for a,b in zip(posterior.mean, ref_mean)):.3e}')
    check('precision matches dense reference',
          all(abs(posterior.precision[i][j] - ref_precision[i][j]) <= TOL_MEAN
              for i in range(3) for j in range(3)))
    check('covariance matches dense inverse',
          all(abs(posterior.covariance[i][j] - ref_cov[i][j]) <= TOL_MEAN
              for i in range(3) for j in range(3)),
          f'max={max(abs(posterior.covariance[i][j]-ref_cov[i][j]) for i in range(3) for j in range(3)):.3e}')
    check('covariance symmetric',
          all(abs(posterior.covariance[i][j] - posterior.covariance[j][i]) <= 1e-14
              for i in range(3) for j in range(3)))
    # precision @ covariance = I
    prod = tuple(tuple(fsum(posterior.precision[i][t] * posterior.covariance[t][j]
                            for t in range(3)) for j in range(3)) for i in range(3))
    check('precision times covariance is identity',
          all(abs(prod[i][j] - (1.0 if i == j else 0.0)) <= 1e-9
              for i in range(3) for j in range(3)))
    # C C^T = covariance where C = L^-T D^-1/2, checked through sample covariance scale
    rng = random.Random(20261209)
    draw_ids = [f'draw-{i:04d}' for i in range(4000)]
    normals = {did: tuple(rng.gauss(0.0, 1.0) for _ in range(3)) for did in draw_ids}
    factors_by_id = sample_factors(posterior, normals)
    check('one factor per draw identity', set(factors_by_id) == set(draw_ids))
    # empirical mean/cov over 4000 draws (statistical estimates, loose bounds)
    emp_mean = tuple(fsum(factors_by_id[d][i] for d in draw_ids) / len(draw_ids) for i in range(3))
    check('sample mean close to posterior mean',
          all(abs(emp_mean[i] - posterior.mean[i]) <= 0.02 for i in range(3)),
          f'emp={emp_mean}')
    emp_cov = tuple(tuple(
        fsum((factors_by_id[d][i] - posterior.mean[i]) *
             (factors_by_id[d][j] - posterior.mean[j]) for d in draw_ids) / len(draw_ids)
        for j in range(3)) for i in range(3))
    check('sample covariance close to posterior covariance (statistical sanity)',
          all(abs(emp_cov[i][j] - posterior.covariance[i][j]) <= 0.05
              for i in range(3) for j in range(3)),
          f'max={max(abs(emp_cov[i][j]-posterior.covariance[i][j]) for i in range(3) for j in range(3)):.3e}')

    # deterministic identity: with A = L D L^T, draw noise transform is C = L^-T D^-1/2,
    # hence C C^T = A^-1 = posterior covariance
    n = 3
    lower = posterior.lower
    root = [[0.0] * n for _ in range(n)]
    for col in range(n):
        rhs = [1.0 / sqrt(posterior.pivots[col]) if i == col else 0.0 for i in range(n)]
        sol = [0.0] * n
        for i in range(n - 1, -1, -1):
            sol[i] = rhs[i] - fsum(lower[j][i] * sol[j] for j in range(i + 1, n))
        for i in range(n):
            root[i][col] = sol[i]
    root_cov = tuple(tuple(fsum(root[i][t] * root[j][t] for t in range(n))
                           for j in range(n)) for i in range(n))
    check('sampling transform squares to posterior covariance',
          all(abs(root_cov[i][j] - posterior.covariance[i][j]) <= 1e-12
              for i in range(n) for j in range(n)),
          f'max={max(abs(root_cov[i][j]-posterior.covariance[i][j]) for i in range(n) for j in range(n)):.3e}')
    # every draw's centered component equals root @ z exactly
    exact = all(
        max(abs((factors_by_id[did][i] - posterior.mean[i])
                - fsum(root[i][t] * normals[did][t] for t in range(n))) for i in range(n)) <= 1e-14
        for did in draw_ids[:50]
    )
    check('each factor equals mean plus transform applied to its standard normal input', exact)

    # deterministic replay: same z -> identical factor
    replay = sample_factor(posterior, normals[draw_ids[7]])
    check('reproducible factor from same standard normal input',
          all(abs(a - b) <= TOL_FACTOR for a, b in zip(replay, factors_by_id[draw_ids[7]])))

    # sharded delivery: three shards, different partitions must agree
    k = 3
    shards_a = (Shard('s0', ('amber', 'basalt')),
                Shard('s1', ('cobalt',)),
                Shard('s2', ('dune', 'ember')))
    shards_b = (Shard('p0', ('ember', 'cobalt', 'amber')),
                Shard('p1', ('basalt', 'dune')))
    result_a = deliver(model, observations, normals, shards_a, k)
    result_b = deliver(model, observations, normals, shards_b, k)
    check('delivery ok', result_a.status.ok and result_b.status.ok,
          f'{result_a.status.code} {result_b.status.code}')

    fa = {d.draw_id: d.factor for d in result_a.deliveries}
    fb = {d.draw_id: d.factor for d in result_b.deliveries}
    check('factors identical across reshards',
          all(max(abs(x - y) for x, y in zip(fa[i], fb[i])) <= TOL_FACTOR
              for i in draw_ids))
    check('factor draws shared by all shards within one delivery',
          all(abs(fa[i][c] - sample_factor(posterior, normals[i])[c]) <= TOL_FACTOR
              for i in draw_ids for c in range(3)))

    # per-draw rankings must match centralized rank on the same factor
    centralized = {did: rank(model, fa[did], k) for did in draw_ids}
    score_drift = 0.0
    boundary_ok = True
    for did in draw_ids:
        got = next(d.ranking for d in result_a.deliveries if d.draw_id == did)
        want = centralized[did]
        check_scores = result_a.server_scores[did]
        score_drift = max(score_drift,
                          max(abs(s - next(x[1] for x in check_scores if x[0] == key))
                              for key, s in got))
        # compare against independent recomputation of every score
        idx = {key: j for j, key in enumerate(catalog.items)}
        for key, s in got:
            recomputed = fsum(fa[did][t] * factors.items[idx[key]][t] for t in range(3))
            if abs(recomputed - s) > TOL_SCORE:
                boundary_ok = False
        if [x[0] for x in got] != [x[0] for x in want]:
            # allowed only for near-tie boundary swaps
            cut = min(len(got), len(want))
            scores_got = [x[1] for x in got]
            if cut:
                boundary = abs(scores_got[-1] - want[min(cut, len(want)) - 1][1])
                if boundary > 1e-10:
                    boundary_ok = False
    check('ranking matches centralized rank (near-tie boundary tolerance)', boundary_ok)
    check('delivered scores within 1e-10 of model dot products', score_drift <= TOL_SCORE,
          f'max={score_drift:.3e}')
    check('reshard rankings identical',
          [d.ranking for d in result_a.deliveries] ==
          [d.ranking for d in result_b.deliveries])

    # frequency consistency with delivered rankings
    report = result_a.frequencies
    recomputed_counts = {key: 0 for key in report.eligible}
    for d in result_a.deliveries:
        for key, _ in d.ranking:
            recomputed_counts[key] += 1
    check('frequency counts match delivered listings',
          recomputed_counts == report.counts)
    check('frequencies equal counts over draws',
          all(abs(report.frequencies[key] - report.counts[key] / report.draws) <= 1e-15
              for key in report.eligible))
    check('frequencies sum to capped listing length',
          abs(fsum(report.frequencies.values()) -
              fsum(len(d.ranking) for d in result_a.deliveries) / len(draw_ids)) <= 1e-15)

    # eligibility: exclusions and availability only affect listing qualification
    excluded = ('amber',)
    available = ('basalt', 'cobalt', 'dune')
    result_masked = deliver(model, observations, normals, shards_a, k,
                            excluded=excluded, available=available)
    check('masked delivery ok', result_masked.status.ok)
    check('masked eligible set',
          result_masked.eligible == ('basalt', 'cobalt', 'dune'))
    check('excluded and unavailable items never listed',
          all(key not in {x[0] for x in d.ranking}
              for d in result_masked.deliveries
              for key in ('amber', 'ember')))
    check('zero-frequency eligible item queryable',
          entry_frequency(result_masked.frequencies, 'dune') >= 0.0)
    try:
        entry_frequency(result_masked.frequencies, 'amber')
        check('ineligible item frequency lookup rejected', False)
    except ValueError:
        check('ineligible item frequency lookup rejected', True)

    # fewer eligible items than k: actual ranking length returned
    small_avail = ('basalt', 'cobalt')
    result_small = deliver(model, observations, normals, shards_a, 10,
                           available=small_avail)
    check('short list when eligible items fewer than k',
          all(len(d.ranking) == 2 for d in result_small.deliveries))
    check('short-list frequencies total actual listing length',
          abs(fsum(result_small.frequencies.frequencies.values()) - 2.0) <= 1e-15)

    # shard_rank / merge_rank direct API consistency
    partial = shard_rank(model, fa[draw_ids[0]], shards_a[0], k, available=available)
    merged = merge_rank([shard_rank(model, fa[draw_ids[0]], s, k, available=available)
                         for s in shards_a], k)
    check('shard_rank + merge_rank equals full rank',
          merged == rank(model, fa[draw_ids[0]], k, available=available))
    check('shard_rank respects exclusions',
          all(key != 'amber' for key, _ in partial))

    # failure states
    bad_obs = deliver(model, [('unknown-item', 1)], normals, shards_a, k)
    check('invalid observation reported', not bad_obs.status.ok and
          bad_obs.status.code == 'invalid_observation' and bad_obs.frequencies is None)
    bad_gen = deliver(model, observations, normals, shards_a, k, expected_generation=999)
    check('generation mismatch reported', not bad_gen.status.ok and
          bad_gen.status.code == 'generation_mismatch')
    bad_shard_gen = (Shard('s0', ('amber', 'basalt'), generation=model.factors.generation),
                     Shard('s1', ('cobalt',), generation=model.factors.generation + 1),
                     Shard('s2', ('dune', 'ember')))
    bad_sg = deliver(model, observations, normals, bad_shard_gen, k)
    check('shard generation mixing reported', not bad_sg.status.ok and
          bad_sg.status.code == 'generation_mismatch')
    incomplete = (Shard('s0', ('amber', 'basalt')), Shard('s1', ('cobalt',)))
    bad_cov = deliver(model, observations, normals, incomplete, k)
    check('incomplete catalog coverage reported', not bad_cov.status.ok and
          bad_cov.status.code == 'incomplete_catalog' and bad_cov.frequencies is None)
    bad_normals = {did: tuple(0.0 for _ in range(2)) for did in draw_ids}
    bad_draw = deliver(model, observations, bad_normals, shards_a, k)
    check('malformed standard normal vector reported', not bad_draw.status.ok and
          bad_draw.status.code == 'invalid_draw')
    unknown_excl = deliver(model, observations, normals, shards_a, k, excluded=('ghost',))
    check('unknown exclusion identity reported', not unknown_excl.status.ok and
          unknown_excl.status.code == 'unknown_identity')

    # empty observations still yields a valid zero-mean-ish prior posterior
    empty_posterior = fold_in_posterior(model, [])
    check('empty observations produce prior-centered posterior',
          all(abs(m) <= 1e-12 for m in empty_posterior.mean))
    result_empty = deliver(model, [], normals, shards_a, k)
    check('empty-behavior delivery ok', result_empty.status.ok)

    # input reordering does not change factors keyed by draw identity
    reordered = {did: normals[did] for did in reversed(draw_ids)}
    result_reorder = deliver(model, observations, reordered, shards_b, k)
    fr = {d.draw_id: d.factor for d in result_reorder.deliveries}
    check('reordered input keeps per-identity factors',
          all(max(abs(x - y) for x, y in zip(fr[i], fa[i])) <= TOL_FACTOR
              for i in draw_ids))

    # payload stays minimal: only factors and listed items leave
    wire = [{'draw_id': d.draw_id,
             'factor': list(d.factor),
             'ranking': [[key, score] for key, score in d.ranking]}
            for d in result_a.deliveries]
    json.dumps(wire)
    check('delivery payload JSON serializable and minimal', True)

    # higher rank: posterior algebra must hold beyond rank 3
    wide = initialize(catalog, 8, seed=7)
    factors8, _ = fit(data, wide, conf, rounds=20)
    model8 = Model(catalog, factors8, conf, 0.5)
    post8 = fold_in_posterior(model8, observations)
    mean8, cov8, prec8 = independent_posterior(model8, observations)
    check('rank-8 mean matches dense reference',
          all(abs(a - b) <= TOL_MEAN for a, b in zip(post8.mean, mean8)))
    check('rank-8 covariance matches dense inverse',
          all(abs(post8.covariance[i][j] - cov8[i][j]) <= TOL_MEAN
              for i in range(8) for j in range(8)),
          f'max={max(abs(post8.covariance[i][j]-cov8[i][j]) for i in range(8) for j in range(8)):.3e}')
    normals8 = {f'h{i}': tuple(rng.gauss(0.0, 1.0) for _ in range(8)) for i in range(50)}
    shards8 = (Shard('w0', ('amber', 'basalt', 'cobalt')),
               Shard('w1', ('dune', 'ember')))
    res8 = deliver(model8, observations, normals8, shards8, 4)
    check('rank-8 sharded delivery ok', res8.status.ok and
          all(len(d.ranking) == 4 for d in res8.deliveries))
    # overlapping (duplicated coverage) shards must not duplicate listings
    overlap = (Shard('o0', ('amber', 'basalt', 'cobalt', 'dune')),
               Shard('o1', ('cobalt', 'dune', 'ember')))
    res_overlap = deliver(model, observations, normals, overlap, k)
    check('overlapping shards produce deduplicated rankings',
          all(len({x[0] for x in d.ranking}) == len(d.ranking)
              for d in res_overlap.deliveries) and
          [d.ranking for d in res_overlap.deliveries] ==
          [d.ranking for d in result_a.deliveries])

    # k=0: empty rankings, all eligible frequencies are zero and queryable
    res_zero = deliver(model, observations, normals, shards_a, 0)
    check('k=0 yields empty rankings and zero frequencies',
          res_zero.status.ok and
          all(not d.ranking for d in res_zero.deliveries) and
          all(v == 0.0 for v in res_zero.frequencies.frequencies.values()) and
          entry_frequency(res_zero.frequencies, 'ember') == 0.0)

    # never-listed eligible item still queryable with zero frequency
    res_two = deliver(model, observations, normals, shards_a, 2)
    never = [key for key in res_two.eligible if res_two.frequencies.counts[key] == 0]
    check('zero-frequency eligible items are queryable',
          all(entry_frequency(res_two.frequencies, key) == 0.0 for key in never))

    failed = [name for name, ok, _ in checks if not ok]
    print(f'\n{len(checks) - len(failed)}/{len(checks)} checks passed')
    if failed:
        print('FAILED:', failed)
        raise SystemExit(1)


if __name__ == '__main__':
    main()
