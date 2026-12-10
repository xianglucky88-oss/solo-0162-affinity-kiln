"""Gaussian fold-in posterior, reproducible factor draws and sharded top-k delivery.

The fold-in target is treated as a Gaussian linear model on the frozen item
generation.  The ridge regularizer is the precision of a zero-mean Gaussian
prior and each catalog observation contributes its confidence as Gaussian
observation precision:

    prior         u ~ N(0, ridge^-1 I)
    observed item p = 1 with precision c = confidence.weight(strength)
    unobserved    p = 0 with precision 1 (full-catalog baseline)

The posterior precision is therefore the same normal-equation matrix built by
``numeric.equation`` and the posterior mean is the centralized fold-in
solution.  Callers supply standard normal vectors carrying a draw identity;
factor draws are deterministic functions of those inputs and are shared by
every shard participating in the same draw.
"""
from dataclasses import dataclass
from heapq import nsmallest
from math import fsum, sqrt, isfinite
from ..numeric.gram import gram
from ..numeric.equation import equation
from ..numeric.ldlt import decompose
from ..numeric.inner import dot


def _rank_key(pair):
    return -pair[1], pair[0]


@dataclass(frozen=True)
class Posterior:
    """Gaussian fold-in posterior bound to one frozen factor generation."""
    generation: int
    mean: tuple
    covariance: tuple
    precision: tuple
    observed: tuple
    lower: tuple
    pivots: tuple


@dataclass(frozen=True)
class Shard:
    """A catalog subset scored by one worker; generation is optional metadata."""
    shard_id: str
    items: tuple
    generation: int | None = None

    def __post_init__(self):
        object.__setattr__(self, 'items', tuple(self.items))
        if not isinstance(self.shard_id, str) or not self.shard_id:
            raise ValueError('invalid shard identity')
        if any(not isinstance(key, str) or not key for key in self.items):
            raise ValueError('invalid shard item')


@dataclass(frozen=True)
class DeliveryStatus:
    ok: bool
    code: str
    message: str


@dataclass(frozen=True)
class DrawDelivery:
    """Wire payload for one draw: factor and the listed products only."""
    draw_id: object
    factor: tuple
    ranking: tuple


@dataclass(frozen=True)
class FrequencyReport:
    draws: int
    eligible: tuple
    counts: dict
    frequencies: dict


@dataclass(frozen=True)
class DeliveryResult:
    status: DeliveryStatus
    generation: int | None
    eligible: tuple
    deliveries: tuple
    frequencies: FrequencyReport | None
    posterior: Posterior | None
    server_scores: dict


def _coalesce(model, observations):
    ids = {v: j for j, v in enumerate(model.catalog.items)}
    grouped = {}
    for key, strength in observations:
        if key not in ids or not isfinite(strength) or strength <= 0:
            raise ValueError('invalid observed item')
        grouped.setdefault(ids[key], []).append(strength)
    return tuple((j, fsum(values)) for j, values in sorted(grouped.items()))


def _solve_factor(lower, pivots, rhs):
    n = len(rhs)
    y = [0.0] * n
    x = [0.0] * n
    for i in range(n):
        y[i] = rhs[i] - fsum(lower[i][j] * y[j] for j in range(i))
    for i in range(n - 1, -1, -1):
        x[i] = y[i] / pivots[i] - fsum(lower[j][i] * x[j] for j in range(i + 1, n))
    return tuple(x)


def _invert_symmetric(lower, pivots):
    n = len(pivots)
    columns = []
    for col in range(n):
        y = [0.0] * n
        for i in range(n):
            target = 1.0 if i == col else 0.0
            y[i] = target - fsum(lower[i][j] * y[j] for j in range(i))
        x = [0.0] * n
        for i in range(n - 1, -1, -1):
            x[i] = y[i] / pivots[i] - fsum(lower[j][i] * x[j] for j in range(i + 1, n))
        columns.append(x)
    raw = [[columns[j][i] for j in range(n)] for i in range(n)]
    return tuple(tuple((raw[i][j] + raw[j][i]) * 0.5 for j in range(n)) for i in range(n))


def fold_in_posterior(model, observations):
    """Mean, covariance and precision of the Gaussian fold-in posterior."""
    rows = _coalesce(model, observations)
    g = gram(model.factors.items)
    precision, rhs = equation(g, model.factors.items, rows, model.confidence, model.ridge)
    lower, pivots = decompose(precision)
    mean = _solve_factor(lower, pivots, rhs)
    covariance = _invert_symmetric(lower, pivots)
    observed = tuple(
        (model.catalog.items[index], strength, model.confidence.weight(strength))
        for index, strength in rows
    )
    return Posterior(
        model.factors.generation,
        mean,
        covariance,
        tuple(map(tuple, precision)),
        observed,
        tuple(map(tuple, lower)),
        tuple(pivots),
    )


def sample_factor(posterior, standard_normal):
    """Draw one user factor: mean + covariance-square-root @ z.

    With A = L D L^T the symmetric square root of A^-1 is L^-T D^-1/2, so the
    draw is reproduced exactly from the caller's standard normal vector.
    """
    z = tuple(standard_normal)
    n = len(posterior.pivots)
    if len(z) != n or any(not isfinite(value) for value in z):
        raise ValueError('invalid standard normal vector')
    lower = posterior.lower
    scaled = [z[i] / sqrt(posterior.pivots[i]) for i in range(n)]
    centered = [0.0] * n
    for i in range(n - 1, -1, -1):
        centered[i] = scaled[i] - fsum(lower[j][i] * centered[j] for j in range(i + 1, n))
    return tuple(posterior.mean[i] + centered[i] for i in range(n))


def sample_factors(posterior, normals):
    """Return ``{draw_id: factor}`` for caller-provided standard normal vectors."""
    if not normals:
        raise ValueError('no factor draws supplied')
    return {draw_id: sample_factor(posterior, z) for draw_id, z in normals.items()}


def _eligible_items(catalog, excluded, available):
    excluded_set = set(excluded)
    allowed = None if available is None else set(available)
    return tuple(
        key for key in catalog.items
        if key not in excluded_set and (allowed is None or key in allowed)
    )


def shard_rank(model, vector, shard, k, excluded=(), available=None):
    """Top-k ranking restricted to one shard, using the shared draw factor."""
    if k < 0:
        raise ValueError('negative requested count')
    known = set(model.catalog.items)
    unknown = [key for key in shard.items if key not in known]
    if unknown:
        raise ValueError('unknown shard item')
    excluded_set = set(excluded)
    allowed = None if available is None else set(available)
    table = {key: model.factors.items[index] for index, key in enumerate(model.catalog.items)}
    candidates = (
        (key, dot(vector, table[key]))
        for key in shard.items
        if key not in excluded_set and (allowed is None or key in allowed)
    )
    return tuple(nsmallest(k, candidates, key=_rank_key))


def merge_rank(partials, k):
    """Merge shard top-k lists with the same score then identity tie rule."""
    if k < 0:
        raise ValueError('negative requested count')
    merged = {}
    for partial in partials:
        for key, score in partial:
            merged[key] = score
    return tuple(nsmallest(k, merged.items(), key=_rank_key))


def entry_frequency(report, item):
    """Look up a listing frequency; zero is returned for eligible never-listed items."""
    if item not in report.frequencies:
        raise ValueError('item not eligible in this delivery')
    return report.frequencies[item]


def _failure(status, generation=None, eligible=()):
    return DeliveryResult(status, generation, tuple(eligible), (), None, None, {})


def deliver(model, observations, normals, shards, k, excluded=(), available=None,
            expected_generation=None):
    """Build the posterior, draw factors and run sharded top-k delivery.

    Returns a :class:`DeliveryResult`.  When behavior, catalog or generation
    inputs are incomplete the result carries an explicit failure status and no
    frequency report is delivered.  Fold-in details, the posterior and the
    scores of unlisted products remain server-side (``posterior`` and
    ``server_scores``); only per-draw factors and listed products leave in
    ``deliveries``.
    """
    if k < 0:
        raise ValueError('negative requested count')
    generation = model.factors.generation
    catalog_keys = set(model.catalog.items)

    if expected_generation is not None and expected_generation != generation:
        return _failure(DeliveryStatus(False, 'generation_mismatch',
                                       f'expected generation {expected_generation}, model is {generation}'),
                        generation)
    bad_shard_generation = sorted({
        s.shard_id for s in shards if s.generation is not None and s.generation != generation
    })
    if bad_shard_generation:
        return _failure(DeliveryStatus(False, 'generation_mismatch',
                                       f'shard generation mismatch: {bad_shard_generation}'), generation)

    try:
        posterior = fold_in_posterior(model, observations)
    except ValueError as exc:
        return _failure(DeliveryStatus(False, 'invalid_observation', str(exc)), generation)

    rank_width = len(posterior.pivots)
    if not isinstance(normals, dict) or not normals:
        return _failure(DeliveryStatus(False, 'invalid_draw', 'standard normal vectors are required'),
                        generation)
    for draw_id, z in normals.items():
        if len(tuple(z)) != rank_width or any(not isfinite(value) for value in z):
            return _failure(DeliveryStatus(False, 'invalid_draw',
                                           f'draw {draw_id!r} must contain {rank_width} finite standard normals'),
                            generation)

    unknown_identities = sorted(
        {key for s in shards for key in s.items if key not in catalog_keys}
        | {key for key in (*excluded, *(available or ())) if key not in catalog_keys}
    )
    if unknown_identities:
        return _failure(DeliveryStatus(False, 'unknown_identity',
                                       f'identities absent from catalog: {unknown_identities}'), generation)

    covered = {key for s in shards for key in s.items}
    missing = sorted(catalog_keys - covered)
    if missing:
        return _failure(DeliveryStatus(False, 'incomplete_catalog',
                                       f'shards do not cover catalog items: {missing}'), generation)

    eligible = _eligible_items(model.catalog, excluded, available)
    table = model.factors.items
    index = {key: j for j, key in enumerate(model.catalog.items)}

    deliveries = []
    server_scores = {}
    counts = {key: 0 for key in eligible}
    for draw_id in sorted(normals, key=lambda item: str(item)):
        factor = sample_factor(posterior, normals[draw_id])
        partials = []
        scores = {}
        for shard in shards:
            partial = []
            for key in shard.items:
                if key not in counts:
                    continue
                score = dot(factor, table[index[key]])
                scores[key] = score
                partial.append((key, score))
            partials.append(tuple(nsmallest(k, partial, key=_rank_key)))
        ranking = merge_rank(partials, k)
        for key, _ in ranking:
            counts[key] += 1
        server_scores[draw_id] = tuple(sorted(scores.items()))
        deliveries.append(DrawDelivery(draw_id, factor, ranking))

    total = len(deliveries)
    frequencies = {key: counts[key] / total for key in eligible}
    report = FrequencyReport(total, eligible, dict(counts), frequencies)
    return DeliveryResult(
        DeliveryStatus(True, 'ok', 'delivery complete'),
        generation,
        eligible,
        tuple(deliveries),
        report,
        posterior,
        server_scores,
    )
