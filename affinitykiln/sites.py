"""Site-resident raw behavior shards with round-barriered joint training.

A single user may leave several behaviors on the same item at several
sites.  The raw ``Interaction`` details stay inside each :class:`Site`; a
site only exposes the coalesced per-pair cumulative strength of its local
behaviors as a :class:`SiteLedger`, bound to one training round in a
:class:`RoundContribution`.

The :class:`SiteCoordinator` collects the required sites' contributions for
one round, merges the site cumulative intensities into the complete
behavior table (the same coalescing and confidence convention as the
centralized training), and runs the existing exact alternating update
(:func:`affinitykiln.training.round.update`).  Consequently, splitting one
event stream by site, splitting one user-item pair across sites, or adding
empty sites reproduces the centralized round-by-round user factors, item
factors and whole-batch loss within :data:`EQUIVALENCE_TOLERANCE` (1e-8).

A round produces a :class:`Publication` that binds the factor generation,
the round loss and the serving :class:`~affinitykiln.serving.model.Model`
together.  Publication is only possible after every required site has
submitted its contribution for that exact round/generation; a stale or
mixed-round contribution is rejected and an incomplete round never publishes.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from math import fsum, isfinite
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from .schema import Interaction
from .catalog import Catalog
from .sparse import Sparse
from .confidence import Confidence
from .factors import Factors
from .initialize import initialize
from .training.round import update
from .training.objective import loss
from .numeric.inner import dot
from .serving.model import Model
from .serving.batch import Request, batch
from .serving.ranking import rank
from .serving.scoring import score, user_vector

EQUIVALENCE_TOLERANCE = 1e-8
BUNDLE_KIND = 'affinitykiln.site-publication'
BUNDLE_FORMAT = 1

__all__ = [
    'EQUIVALENCE_TOLERANCE', 'BUNDLE_KIND', 'BUNDLE_FORMAT',
    'SiteTrainingError', 'UnknownSiteError', 'RoundInProgressError',
    'DuplicateContributionError', 'MixedRoundError', 'MissingContributionError',
    'PublicationError',
    'Site', 'SiteLedger', 'RoundTicket', 'RoundContribution',
    'CompletedRound', 'Publication', 'JointResult', 'SiteCoordinator',
    'normalize_sites', 'merge_ledgers', 'build_table', 'exact_partials',
    'group_events_by_site', 'load_sites_dir',
    'centralized_rounds', 'equivalence_report', 'recheck_batch',
    'joint_fit', 'fit_sites', 'train_sites', 'joint_train',
    'run_site_training', 'train_joint_model', 'train_site_model',
    'joint_session', 'cli',
]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------

class SiteTrainingError(ValueError):
    """Base class for site-partitioned joint training protocol errors."""


class UnknownSiteError(SiteTrainingError):
    """A contribution references a site that is not registered."""


class RoundInProgressError(SiteTrainingError):
    """A new round was started before the open round was completed."""


class DuplicateContributionError(SiteTrainingError):
    """A site submitted more than one contribution for the same round."""


class MixedRoundError(SiteTrainingError):
    """A contribution belongs to a different round or factor generation."""


class MissingContributionError(SiteTrainingError):
    """One or more required sites have not delivered this round's contribution."""

    def __init__(self, round_number: int, missing: Sequence[str]):
        self.round_number = round_number
        self.missing = tuple(missing)
        super().__init__(
            f'round {round_number} is missing contributions from required sites: '
            + ', '.join(self.missing))


class PublicationError(SiteTrainingError):
    """A publication was requested without a complete, bound round."""


# ---------------------------------------------------------------------------
# Site-local data: raw details stay here; only cumulative ledgers leave.
# ---------------------------------------------------------------------------

def exact_partials(values: Sequence[float]) -> tuple[float, ...]:
    """Exact error-free sum representation (Shewchuk/Knuth two-sum).

    The returned non-overlapping floats satisfy ``fsum(partials) ==
    fsum(values)`` as correctly rounded floats and their exact real sum
    equals the exact sum of ``values``.  Sites use this to contribute a
    cumulative intensity that can be merged across sites without the
    rounding loss of a second ``fsum`` of already-rounded site totals,
    while never exposing the individual behavior records.
    """
    partials: list[float] = []
    for x in values:
        i = 0
        for y in partials:
            if abs(x) < abs(y):
                x, y = y, x
            hi = x + y
            lo = y - (hi - x)
            if lo != 0.0:
                partials[i] = lo
                i += 1
            x = hi
        del partials[i:]
        partials.append(x)
    return tuple(partials)


@dataclass(frozen=True)
class SiteLedger:
    """Coalesced cumulative strengths of one site, keyed by catalog ordinals.

    ``totals`` holds the site-local rounded cumulative strength per pair
    (diagnostics and fallback); ``parts`` carries the exact sum
    representation of the local raw strengths per pair so the coordinator
    can merge several sites into a global total bit-identical to one
    centralized :func:`math.fsum` over all behaviors.
    """

    site_id: str
    totals: tuple[tuple[int, int, float], ...]
    parts: tuple[tuple[int, int, tuple[float, ...]], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, 'totals', tuple(self.totals))
        object.__setattr__(self, 'parts', tuple(self.parts))
        for triple in self.totals:
            if len(triple) != 3 or not all(isinstance(x, int) for x in triple[:2]):
                raise ValueError('invalid ledger total')
            i, j, value = triple
            if not isfinite(value) or value <= 0:
                raise ValueError('invalid ledger strength')

    def mapping(self) -> dict[tuple[int, int], float]:
        return {(i, j): value for i, j, value in self.totals}

    def part_map(self) -> dict[tuple[int, int], tuple[float, ...]]:
        return {(i, j): partials for i, j, partials in self.parts}

    def total_strength(self) -> float:
        return fsum(value for _, _, value in self.totals)

    def pair_count(self) -> int:
        return len(self.totals)


@dataclass(frozen=True)
class Site:
    """A station holding its raw interaction details locally.

    ``events`` are never read by the coordinator directly; the only data a
    site emits is its :class:`SiteLedger` through :meth:`contribute`.
    """

    site_id: str
    events: tuple[Interaction, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.site_id, str) or not self.site_id:
            raise ValueError('site id must be a non-empty string')
        object.__setattr__(self, 'events', tuple(self.events))
        for event in self.events:
            if not isinstance(event, Interaction):
                raise TypeError('site events must be Interaction records')

    def ledger(self, catalog: Catalog) -> SiteLedger:
        """Coalesce this site's repeated events per user-item pair.

        Per-pair cumulative intensity follows the same grouping and
        :func:`math.fsum` rule as
        :func:`affinitykiln.observations.aggregate`, and additionally keeps
        the exact sum partials needed for bit-exact cross-site merging.
        An empty site yields an empty ledger.
        """
        users, items = catalog.indexes()
        grouped: dict[tuple[int, int], list[float]] = {}
        for event in self.events:
            if event.user not in users or event.item not in items:
                raise ValueError('unknown identity')
            grouped.setdefault((users[event.user], items[event.item]), [])
            grouped[(users[event.user], items[event.item])].append(event.strength)
        totals = tuple(
            (i, j, fsum(values))
            for (i, j), values in sorted(grouped.items()))
        parts = tuple(
            (i, j, exact_partials(values))
            for (i, j), values in sorted(grouped.items()))
        return SiteLedger(self.site_id, totals, parts)

    def contribute(self, ticket: 'RoundTicket') -> 'RoundContribution':
        """Build this site's round-bound contribution from its raw events."""
        if not isinstance(ticket, RoundTicket):
            raise TypeError('contribute expects a RoundTicket')
        ledger = self.ledger(ticket.catalog)
        return RoundContribution(
            site_id=self.site_id,
            round_number=ticket.round_number,
            generation=ticket.generation,
            ledger=ledger,
        )


def group_events_by_site(events: Sequence[Interaction]) -> dict[str, tuple[Interaction, ...]]:
    """Group tagged interactions by their optional ``Interaction.site``."""
    grouped: dict[str, list[Interaction]] = {}
    for event in events:
        if not isinstance(event, Interaction):
            raise TypeError('events must be Interaction records')
        grouped.setdefault(event.site or 'site-0', []).append(event)
    return {site_id: tuple(rows) for site_id, rows in grouped.items()}


def normalize_sites(sites) -> tuple[Site, ...]:
    """Accept Site objects, ``{site_id: events}`` maps, ``(id, events)`` pairs
    and plain iterables of events (auto-numbered shards)."""
    if isinstance(sites, Site):
        return (sites,)
    if isinstance(sites, Mapping):
        normalized = []
        for key, payload in sites.items():
            site_id = str(key)
            if isinstance(payload, Site):
                normalized.append(payload if payload.site_id == site_id
                                   else Site(site_id, payload.events))
            else:
                normalized.append(Site(site_id, _as_events(payload)))
        return tuple(normalized)

    materialized = tuple(sites)
    if not materialized:
        return ()
    if all(isinstance(item, Interaction) for item in materialized):
        return (Site('site-0', materialized),)
    normalized = []
    for index, item in enumerate(materialized):
        if isinstance(item, Site):
            normalized.append(item)
        elif isinstance(item, Mapping) and 'site_id' in item:
            normalized.append(Site(
                str(item['site_id']), _as_events(item.get('events', ()))))
        elif isinstance(item, (tuple, list)) and len(item) == 2 \
                and isinstance(item[0], str) and isinstance(item[1], Iterable) \
                and not isinstance(item[1], (str, bytes)):
            normalized.append(Site(item[0], _as_events(item[1])))
        else:
            normalized.append(Site(f'site-{index}', _as_events(item)))
    return tuple(normalized)


def _as_events(payload) -> tuple[Interaction, ...]:
    if isinstance(payload, Interaction):
        return (payload,)
    if isinstance(payload, (str, bytes)) or not isinstance(payload, Iterable):
        raise TypeError('site payload must be an iterable of Interaction')
    return tuple(payload)


# ---------------------------------------------------------------------------
# Round protocol objects
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RoundTicket:
    """Immutable broadcast snapshot for one round.

    ``round_number`` is 1-based; ``generation`` is the factor generation the
    round starts from (the published result carries ``generation + 1``).
    """

    round_number: int
    generation: int
    factors: Factors
    catalog: Catalog

    def __post_init__(self) -> None:
        if not isinstance(self.round_number, int) or self.round_number < 1:
            raise ValueError('round_number must be a positive int')
        if not isinstance(self.generation, int) or self.generation < 0:
            raise ValueError('generation must be a non-negative int')
        if not isinstance(self.factors, Factors) or not isinstance(self.catalog, Catalog):
            raise TypeError('ticket requires Factors and Catalog')


@dataclass(frozen=True)
class RoundContribution:
    """One required site's contribution for exactly one round."""

    site_id: str
    round_number: int
    generation: int
    ledger: SiteLedger

    def __post_init__(self) -> None:
        if not isinstance(self.site_id, str) or not self.site_id:
            raise ValueError('contribution site id must be non-empty')
        if self.ledger.site_id != self.site_id:
            raise ValueError('contribution ledger site id mismatch')


# ---------------------------------------------------------------------------
# Table assembly: merge site cumulative intensities into the complete table
# ---------------------------------------------------------------------------

def build_table(catalog: Catalog, totals: Mapping[tuple[int, int], float]) -> Sparse:
    """Build the canonical row/column sparse access from ordinal pair totals."""
    rows = [[] for _ in catalog.users]
    columns = [[] for _ in catalog.items]
    for (i, j), value in sorted(totals.items()):
        if not (0 <= i < len(catalog.users) and 0 <= j < len(catalog.items)):
            raise ValueError('behavior pair index outside catalog')
        rows[i].append((j, value))
        columns[j].append((i, value))
    return Sparse(tuple(map(tuple, rows)), tuple(map(tuple, columns)))


def merge_ledgers(ledgers: Iterable[SiteLedger], catalog: Catalog) -> Sparse:
    """Merge site-local cumulative strengths per global user-item pair.

    When every ledger carries exact sum partials (the normal
    :class:`Site` path), all partials for a pair are summed with a single
    :func:`math.fsum`, yielding the same correctly-rounded cumulative
    intensity as centralized ``Sparse.build(catalog, all_events)`` -- so
    the unchanged confidence transform and round solver reproduce the
    centralized trajectory bit-for-bit.  Ledgers without partials fall
    back to summing their rounded site totals.

    Confidence is applied later by the unchanged training equation and
    objective code, after the global cumulative total is formed; repeated
    behaviors split across sites therefore count as one intensity.
    """
    ledger_list = tuple(ledgers)
    total_by_pair: dict[tuple[int, int], list[float]] = {}
    parts_by_pair: dict[tuple[int, int], list[float]] = {}
    exact_complete: dict[tuple[int, int], bool] = {}
    for ledger in ledger_list:
        part_map = ledger.part_map()
        for i, j, value in ledger.totals:
            key = (i, j)
            if not (0 <= i < len(catalog.users) and 0 <= j < len(catalog.items)):
                raise ValueError('ledger index outside catalog')
            total_by_pair.setdefault(key, []).append(value)
            partials = part_map.get(key)
            if partials is not None:
                parts_by_pair.setdefault(key, []).extend(partials)
                exact_complete[key] = exact_complete.get(key, True)
            else:
                exact_complete[key] = False
    merged = {}
    for key in sorted(total_by_pair):
        if exact_complete.get(key, False) and parts_by_pair.get(key):
            merged[key] = fsum(parts_by_pair[key])
        else:
            merged[key] = fsum(total_by_pair[key])
    return build_table(catalog, merged)


def centralized_rounds(catalog: Catalog,
                        events: Sequence[Interaction],
                        confidence: Confidence,
                        ridge: float,
                        initial: Factors,
                        rounds: int):
    """Run the existing centralized round update for ``rounds`` rounds.

    Returns ``(sparse, steps)`` where each step is the library
    :class:`~affinitykiln.training.round.Round` for that round; this is the
    reference every site partition must match.
    """
    if not isinstance(rounds, int) or rounds < 0:
        raise ValueError('rounds must be a non-negative int')
    if not isfinite(ridge) or ridge <= 0:
        raise ValueError('ridge must be finite and positive')
    table = Sparse.build(catalog, tuple(events))
    current = initial
    steps = []
    for _ in range(rounds):
        step = update(table, current, confidence, ridge)
        steps.append(step)
        current = step.factors
    return table, tuple(steps)


# ---------------------------------------------------------------------------
# Completed round and same-round publication
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CompletedRound:
    """The verified result of one fully gathered site round."""

    round_number: int
    start_generation: int
    factors: Factors
    loss: float
    residual: float
    site_ids: tuple[str, ...]

    @property
    def generation(self) -> int:
        return self.factors.generation

    def make_model(self, catalog: Catalog, confidence: Confidence, ridge: float) -> Model:
        return Model(catalog, self.factors, confidence, ridge)

    def make_publication(self, catalog: Catalog, confidence: Confidence,
                         ridge: float) -> 'Publication':
        return Publication(
            round_number=self.round_number,
            generation=self.generation,
            model=self.make_model(catalog, confidence, ridge),
            loss=self.loss,
            residual=self.residual,
            site_ids=self.site_ids,
        )


@dataclass(frozen=True)
class Publication:
    """A released model bound to the exact round loss that produced it.

    ``model.factors.generation`` must equal ``generation``; the loss is the
    whole-batch loss returned by the same
    :func:`~affinitykiln.training.round.update` call that produced the
    factors.  The existing batch recommendation entry consumes
    :attr:`model` directly, so score re-checks and deterministic tie
    ordering use exactly this round's factors.
    """

    round_number: int
    generation: int
    model: Model
    loss: float
    residual: float
    site_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.model, Model):
            raise TypeError('publication requires a serving Model')
        if self.model.factors.generation != self.generation:
            raise PublicationError(
                f'publication generation {self.generation} does not match '
                f'model generation {self.model.factors.generation}')
        if not isfinite(self.loss) or not isfinite(self.residual):
            raise PublicationError('publication loss/residual must be finite')
        object.__setattr__(self, 'site_ids', tuple(self.site_ids))

    @property
    def round(self) -> int:
        return self.round_number

    def batch(self, requests: Sequence[Request]):
        """Run the existing batch recommendation entry on this round model."""
        return batch(self.model, tuple(requests))

    def rank_for(self, user: str, count: int, excluded: Sequence[str] = (),
                 available: Sequence[str] | None = None):
        return rank(self.model, user_vector(self.model, user),
                    count, tuple(excluded),
                    None if available is None else tuple(available))

    def scores(self, user: str):
        return score(self.model, user_vector(self.model, user))

    def bundle(self) -> dict:
        model = self.model
        return {
            'kind': BUNDLE_KIND,
            'format': BUNDLE_FORMAT,
            'round': self.round_number,
            'generation': self.generation,
            'loss': self.loss,
            'residual': self.residual,
            'site_ids': list(self.site_ids),
            'users': list(model.catalog.users),
            'items': list(model.catalog.items),
            'user_factors': [list(map(float, row)) for row in model.factors.users],
            'item_factors': [list(map(float, row)) for row in model.factors.items],
            'factor_generation': model.factors.generation,
            'alpha': model.confidence.alpha,
            'logarithmic': model.confidence.logarithmic,
            'ridge': model.ridge,
        }

    def write(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('w', encoding='utf-8') as handle:
            json.dump(self.bundle(), handle, allow_nan=False, indent=2, sort_keys=True)
        return path

    @classmethod
    def from_bundle(cls, data: Mapping | str | bytes) -> 'Publication':
        if isinstance(data, (str, bytes)):
            data = json.loads(data)
        if not isinstance(data, Mapping) or data.get('kind') != BUNDLE_KIND:
            raise PublicationError('not an affinitykiln site publication bundle')
        catalog = Catalog(tuple(data['users']), tuple(data['items']))
        generation = int(data.get('factor_generation', data['generation']))
        factors = Factors(
            tuple(tuple(float(x) for x in row) for row in data['user_factors']),
            tuple(tuple(float(x) for x in row) for row in data['item_factors']),
            generation,
        )
        confidence = Confidence(float(data['alpha']), bool(data['logarithmic']))
        model = Model(catalog, factors, confidence, float(data['ridge']))
        return cls(
            round_number=int(data['round']),
            generation=int(data['generation']),
            model=model,
            loss=float(data['loss']),
            residual=float(data['residual']),
            site_ids=tuple(data.get('site_ids', ())),
        )

    @classmethod
    def read(cls, path: str | Path) -> 'Publication':
        with Path(path).open('r', encoding='utf-8') as handle:
            return cls.from_bundle(json.load(handle))


# ---------------------------------------------------------------------------
# Coordinator with the per-round arrival barrier
# ---------------------------------------------------------------------------

class SiteCoordinator:
    """Gather round-bound site contributions and publish complete rounds.

    Typical push protocol::

        coord = SiteCoordinator(catalog, conf, ridge, initial, sites)
        ticket = coord.begin_round()
        for site in sites:
            coord.submit(site.contribute(ticket))
        record = coord.complete_round()   # raises if a required site is missing
        publication = coord.publish()    # the same-round model + loss

    The pull convenience :meth:`run_round` drives every registered site.
    """

    def __init__(self,
                 catalog: Catalog,
                 confidence: Confidence,
                 ridge: float,
                 initial: Factors,
                 sites: Iterable[Site] | Mapping,
                 *,
                 required: Sequence[str] | None = None):
        if not isinstance(catalog, Catalog):
            raise TypeError('catalog must be a Catalog')
        if not isinstance(confidence, Confidence):
            raise TypeError('confidence must be a Confidence')
        if not isinstance(initial, Factors):
            raise TypeError('initial must be a Factors')
        if not isfinite(ridge) or ridge <= 0:
            raise ValueError('ridge must be finite and positive')
        self.catalog = catalog
        self.confidence = confidence
        self.ridge = ridge
        self._sites = tuple(normalize_sites(sites))
        ids = [site.site_id for site in self._sites]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError('sites must have unique non-empty ids')
        self.site_ids: tuple[str, ...] = tuple(ids)
        self._by_id = {site.site_id: site for site in self._sites}
        if required is None:
            self.required: tuple[str, ...] = self.site_ids
        else:
            self.required = tuple(required)
            for site_id in self.required:
                if site_id not in self._by_id:
                    raise UnknownSiteError(f'required site is not registered: {site_id}')
        self.current = initial
        self.completed_rounds = 0
        self.records: list[CompletedRound] = []
        self._ticket: RoundTicket | None = None
        self._received: dict[str, RoundContribution] = {}
        self._publication: Publication | None = None

    # -- inspection ---------------------------------------------------------

    def site(self, site_id: str) -> Site:
        try:
            return self._by_id[site_id]
        except KeyError:
            raise UnknownSiteError(f'unknown site: {site_id}') from None

    @property
    def open_ticket(self) -> RoundTicket | None:
        return self._ticket

    @property
    def publication(self) -> Publication | None:
        """The latest completed round's publication, or ``None``."""
        return self._publication

    def received_sites(self) -> tuple[str, ...]:
        return tuple(sid for sid in self.site_ids if sid in self._received)

    def missing_required(self) -> tuple[str, ...]:
        return tuple(sid for sid in self.required if sid not in self._received)

    # -- round state machine ------------------------------------------------

    def begin_round(self) -> RoundTicket:
        if self._ticket is not None:
            raise RoundInProgressError(
                f'round {self._ticket.round_number} is still open')
        ticket = RoundTicket(
            round_number=self.completed_rounds + 1,
            generation=self.current.generation,
            factors=self.current,
            catalog=self.catalog,
        )
        self._ticket = ticket
        self._received = {}
        return ticket

    def submit(self, contribution: RoundContribution) -> None:
        if not isinstance(contribution, RoundContribution):
            raise TypeError('submit expects a RoundContribution')
        ticket = self._ticket
        if ticket is None:
            raise SiteTrainingError('no open round; call begin_round() first')
        if contribution.site_id not in self._by_id:
            raise UnknownSiteError(f'unknown site: {contribution.site_id}')
        if (contribution.round_number != ticket.round_number
                or contribution.generation != ticket.generation):
            raise MixedRoundError(
                f'contribution from site {contribution.site_id} is tagged '
                f'round {contribution.round_number}/generation '
                f'{contribution.generation}, expected round '
                f'{ticket.round_number}/generation {ticket.generation}')
        if contribution.site_id in self._received:
            raise DuplicateContributionError(
                f'site {contribution.site_id} already contributed to round '
                f'{ticket.round_number}')
        self._received[contribution.site_id] = contribution

    def complete_round(self) -> CompletedRound:
        ticket = self._ticket
        if ticket is None:
            raise SiteTrainingError('no open round; call begin_round() first')
        missing = self.missing_required()
        if missing:
            # Keep the round open so late arrivals can still complete it;
            # nothing is published in the meantime.
            raise MissingContributionError(ticket.round_number, missing)

        ledgers = tuple(self._received[sid].ledger
                        for sid in self.site_ids if sid in self._received)
        table = merge_ledgers(ledgers, self.catalog)
        step = update(table, self.current, self.confidence, self.ridge)
        contributed = tuple(sid for sid in self.site_ids if sid in self._received)
        record = CompletedRound(
            round_number=ticket.round_number,
            start_generation=ticket.generation,
            factors=step.factors,
            loss=step.loss,
            residual=step.residual,
            site_ids=contributed,
        )
        self.records.append(record)
        self.current = step.factors
        self.completed_rounds += 1
        self._publication = record.make_publication(
            self.catalog, self.confidence, self.ridge)
        self._ticket = None
        self._received = {}
        return record

    def run_round(self, *, site_ids: Sequence[str] | None = None) -> CompletedRound:
        """Pull one contribution from every listed (default: registered) site."""
        ticket = self.begin_round()
        ids = self.site_ids if site_ids is None else tuple(site_ids)
        for site_id in ids:
            self.submit(self.site(site_id).contribute(ticket))
        return self.complete_round()

    def train(self, rounds: int) -> tuple[CompletedRound, ...]:
        if not isinstance(rounds, int) or rounds < 0:
            raise ValueError('rounds must be a non-negative int')
        return tuple(self.run_round() for _ in range(rounds))

    def publish(self) -> Publication:
        if self._publication is None:
            raise PublicationError('no completed round available to publish')
        return self._publication


# ---------------------------------------------------------------------------
# High-level joint training
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class JointResult:
    """All per-round records, the loss trace and the final bound publication."""

    catalog: Catalog
    confidence: Confidence
    ridge: float
    sites: tuple[Site, ...]
    records: tuple[CompletedRound, ...]
    trace: tuple[float, ...]
    publication: Publication

    @property
    def factors(self) -> Factors:
        return self.publication.model.factors

    @property
    def model(self) -> Model:
        return self.publication.model

    @property
    def loss(self) -> float:
        return self.publication.loss

    @property
    def generation(self) -> int:
        return self.publication.generation

    def batch(self, requests: Sequence[Request]):
        return self.publication.batch(requests)

    def recheck(self, requests: Sequence[Request]):
        return recheck_batch(self.publication, requests)


def joint_fit(catalog: Catalog,
              sites: Iterable[Site] | Mapping,
              *,
              confidence: Confidence | None = None,
              ridge: float = 0.2,
              rounds: int = 20,
              initial: Factors | None = None,
              rank: int = 3,
              seed: int = 19,
              required: Sequence[str] | None = None) -> JointResult:
    """Train the shared implicit model from site-resident behavior shards.

    Uses the identical catalog, seeded initial factors, confidence policy,
    ridge and round count as centralized ``fit``/``update``.  Every round
    is barrier-gated through :class:`SiteCoordinator`; the returned
    :class:`JointResult` carries one :class:`CompletedRound` per round and a
    :class:`Publication` for the final round whose model and loss are bound
    to the same generation.
    """
    if confidence is None:
        confidence = Confidence()
    if not isinstance(rounds, int) or rounds < 0:
        raise ValueError('rounds must be a non-negative int')
    if not isfinite(ridge) or ridge <= 0:
        raise ValueError('ridge must be finite and positive')
    site_tuple = normalize_sites(sites)
    if initial is None:
        initial = initialize(catalog, rank, seed)

    coordinator = SiteCoordinator(
        catalog, confidence, ridge, initial, site_tuple, required=required)

    # First acquire the complete cumulative behavior table from the site
    # ledgers (raw details remain at the sites); its initial loss seeds the
    # trace exactly like the centralized session's history[0].
    full_table = merge_ledgers(
        tuple(site.ledger(catalog) for site in site_tuple), catalog)
    initial_loss = loss(full_table, initial, confidence, ridge)

    records = coordinator.train(rounds)
    trace = (initial_loss,) + tuple(record.loss for record in records)

    if records:
        publication = coordinator.publish()
    else:
        publication = Publication(
            round_number=0,
            generation=initial.generation,
            model=Model(catalog, initial, confidence, ridge),
            loss=initial_loss,
            residual=0.0,
            site_ids=coordinator.site_ids,
        )
    return JointResult(
        catalog=catalog, confidence=confidence, ridge=ridge,
        sites=site_tuple, records=records, trace=trace,
        publication=publication,
    )


# Descriptive aliases for callers that prefer the task vocabulary.
fit_sites = joint_fit
train_sites = joint_fit
joint_train = joint_fit
run_site_training = joint_fit
SiteTrainer = SiteCoordinator


def train_joint_model(catalog: Catalog,
                      sites: Iterable[Site] | Mapping,
                      **kwargs) -> Model:
    """Run site-resident joint training and return the final round Model.

    The returned :class:`~affinitykiln.serving.model.Model` is exactly the
    one bound to the final publication's loss and generation; pass it to
    the existing ``rank``/``batch`` entry points.
    """
    return joint_fit(catalog, sites, **kwargs).model


train_site_model = train_joint_model


def joint_session(catalog: Catalog,
                  sites: Iterable[Site] | Mapping,
                  *,
                  confidence: Confidence | None = None,
                  ridge: float = 0.2,
                  rounds: int = 20,
                  tolerance: float = 1e-8,
                  initial: Factors | None = None,
                  rank: int = 3,
                  seed: int = 19,
                  required: Sequence[str] | None = None):
    """Site-partitioned counterpart of :func:`affinitykiln.training.session.fit`.

    Drives the barrier-gated coordinator round by round and applies the
    same objective-increase rejection and relative plateau stop as the
    centralized session.  Returns ``(current_factors, loss_history,
    coordinator)``; every history entry corresponds to a fully gathered,
    published round (plus the initial loss).
    """
    if confidence is None:
        confidence = Confidence()
    if not isinstance(rounds, int) or rounds < 0:
        raise ValueError('invalid training controls')
    if not isfinite(ridge) or ridge <= 0 or not isfinite(tolerance) or tolerance < 0:
        raise ValueError('invalid training controls')
    site_tuple = normalize_sites(sites)
    if initial is None:
        initial = initialize(catalog, rank, seed)
    coordinator = SiteCoordinator(
        catalog, confidence, ridge, initial, site_tuple, required=required)
    table = merge_ledgers(
        tuple(site.ledger(catalog) for site in site_tuple), catalog)
    history = [loss(table, initial, confidence, ridge)]
    current = initial
    for _ in range(rounds):
        record = coordinator.run_round()
        if record.loss > history[-1] + 1e-9 * max(1, history[-1]):
            raise ArithmeticError('objective increased')
        history.append(record.loss)
        current = record.factors
        if history[-2] - history[-1] <= tolerance * max(1, history[-2]):
            break
    return current, tuple(history), coordinator


# ---------------------------------------------------------------------------
# Verification helpers
# ---------------------------------------------------------------------------

def recheck_batch(publication: Publication,
                  requests: Sequence[Request]) -> dict:
    """Run the existing ``batch`` entry and independently recompute scores
    and deterministic ``(-score, item key)`` tie ordering from the
    publication's round model.  Raises ``AssertionError`` on any mismatch.
    Returns the batch output keyed by request key."""
    model = publication.model
    produced = batch(model, tuple(requests))
    for request in requests:
        vector = user_vector(model, request.user)
        scored = [(key, dot(vector, item_vector))
                  for key, item_vector in zip(model.catalog.items,
                                              model.factors.items)]
        excluded = set(request.excluded)
        allowed = None if request.available is None else set(request.available)
        eligible = [(key, value) for key, value in scored
                    if key not in excluded
                    and (allowed is None or key in allowed)]
        expected = tuple(sorted(eligible, key=lambda pair: (-pair[1], pair[0]))
                        [:request.count])
        got = produced[request.key]
        if tuple(got) != expected:
            raise AssertionError(
                f'batch recheck mismatch for request {request.key}: '
                f'{got!r} != recomputed {expected!r}')
        for (key, value), (got_key, got_score) in zip(expected, got):
            if got_key != key or got_score != value:
                raise AssertionError(f'score recheck mismatch for {request.key}/{key}')
    return produced


def equivalence_report(catalog: Catalog,
                      sites: Iterable[Site] | Mapping,
                      reference_events: Sequence[Interaction],
                      *,
                      confidence: Confidence | None = None,
                      ridge: float = 0.2,
                      rounds: int = 20,
                      initial: Factors | None = None,
                      rank: int = 3,
                      seed: int = 19,
                      tol: float = EQUIVALENCE_TOLERANCE) -> dict:
    """Compare a site partition round-by-round against centralized update.

    Returns a JSON-friendly report with per-round maximum absolute
    differences for user factors, item factors and the whole-batch loss.
    """
    if confidence is None:
        confidence = Confidence()
    if initial is None:
        initial = initialize(catalog, rank, seed)
    result = joint_fit(
        catalog, sites, confidence=confidence, ridge=ridge,
        rounds=rounds, initial=initial)
    _, reference_steps = centralized_rounds(
        catalog, reference_events, confidence, ridge, initial, rounds)

    per_round = []
    worst = 0.0
    for record, reference in zip(result.records, reference_steps):
        user_diff = max(
            abs(a - b)
            for user_row, ref_row in zip(record.factors.users,
                                         reference.factors.users)
            for a, b in zip(user_row, ref_row))
        item_diff = max(
            abs(a - b)
            for item_row, ref_row in zip(record.factors.items,
                                         reference.factors.items)
            for a, b in zip(item_row, ref_row))
        loss_diff = abs(record.loss - reference.loss)
        round_worst = max(user_diff, item_diff, loss_diff)
        worst = max(worst, round_worst)
        per_round.append({
            'round': record.round_number,
            'user_max_abs': user_diff,
            'item_max_abs': item_diff,
            'loss_abs': loss_diff,
            'max_abs': round_worst,
        })
    return {
        'ok': worst <= tol,
        'tol': tol,
        'worst_abs': worst,
        'per_round': per_round,
        'result': result,
    }


# ---------------------------------------------------------------------------
# File-based site layout (one raw-behavior file per site) and CLI
# ---------------------------------------------------------------------------

def load_sites_dir(directory: str | Path) -> tuple[Site, ...]:
    """Load a directory where each ``*.json``/``*.csv`` file is one site.

    JSON files contain either a list of ``{user,item,strength}`` records or
    ``{"site_id": "...", "events": [...]}``.  CSV files have header
    ``user,item,strength`` (an optional ``site`` column is ignored because the
    file name identifies the site).  Raw details stay in these per-site
    files; this loader only turns them into in-process :class:`Site` shards.
    """
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f'sites directory not found: {root}')
    sites = []
    for path in sorted(root.iterdir()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix == '.json':
            data = json.loads(path.read_text(encoding='utf-8'))
            if isinstance(data, Mapping) and 'events' in data:
                site_id = str(data.get('site_id') or path.stem)
                records = data['events']
            else:
                site_id = path.stem
                records = data
            events = tuple(_event_from_mapping(record) for record in records)
            sites.append(Site(site_id, events))
        elif suffix == '.csv':
            with path.open('r', encoding='utf-8', newline='') as handle:
                rows = list(csv.DictReader(handle))
            events = tuple(Interaction(
                str(row['user']), str(row['item']), float(row['strength']))
                for row in rows)
            sites.append(Site(path.stem, events))
    if not sites:
        raise ValueError(f'no site files (.json/.csv) found in {root}')
    return tuple(sites)


def _event_from_mapping(record: Mapping) -> Interaction:
    return Interaction(
        str(record['user']), str(record['item']), float(record['strength']),
        str(record.get('site', '') or ''))


def cli(argv: Sequence[str] | None = None) -> int:
    """Command line entry: verify a site directory against centralized
    training and optionally publish the bound round model bundle."""
    import argparse
    parser = argparse.ArgumentParser(
        prog='python3 -m affinitykiln site-joint',
        description='Site-resident joint implicit-feedback training with '
                    'round-by-round centralized equivalence checks.')
    parser.add_argument('--sites-dir', help='directory with one JSON/CSV file per site')
    parser.add_argument('--catalog',
                        help='optional JSON file {"users": [...], "items": [...]} '
                             'fixing the catalog (including cold entities)')
    parser.add_argument('--demo', action='store_true',
                        help='run the built-in three-partition demonstration')
    parser.add_argument('--rounds', type=int, default=20)
    parser.add_argument('--rank', type=int, default=3)
    parser.add_argument('--seed', type=int, default=19)
    parser.add_argument('--alpha', type=float, default=2.0)
    parser.add_argument('--logarithmic', action='store_true')
    parser.add_argument('--ridge', type=float, default=0.2)
    parser.add_argument('--tol', type=float, default=EQUIVALENCE_TOLERANCE)
    parser.add_argument('--out', help='write the published round bundle JSON here')
    args = parser.parse_args(argv)

    if args.demo:
        from .workflows import site_joint_demo
        report = site_joint_demo(rounds=args.rounds)
        print(json.dumps(report, allow_nan=False))
        return 0 if report.get('all_within_tol') else 1

    if not args.sites_dir:
        parser.error('one of --sites-dir or --demo is required')

    sites = load_sites_dir(args.sites_dir)
    if args.catalog:
        catalog_data = json.loads(Path(args.catalog).read_text(encoding='utf-8'))
        catalog = Catalog(tuple(catalog_data['users']),
                          tuple(catalog_data['items']))
    else:
        users = tuple(sorted({event.user for site in sites for event in site.events}))
        items = tuple(sorted({event.item for site in sites for event in site.events}))
        catalog = Catalog(users, items)
    reference_events = tuple(event for site in sites for event in site.events)
    confidence = Confidence(args.alpha, args.logarithmic)
    initial = initialize(catalog, args.rank, args.seed)
    report = equivalence_report(
        catalog, sites, reference_events, confidence=confidence,
        ridge=args.ridge, rounds=args.rounds, initial=initial, tol=args.tol)
    publication = report['result'].publication
    payload = {
        'ok': report['ok'],
        'tol': report['tol'],
        'worst_abs': report['worst_abs'],
        'per_round': report['per_round'],
        'site_ids': list(publication.site_ids),
        'published': {
            'round': publication.round_number,
            'generation': publication.generation,
            'loss': publication.loss,
            'residual': publication.residual,
        },
    }
    if args.out:
        publication.write(args.out)
        payload['bundle'] = str(args.out)
    print(json.dumps(payload, allow_nan=False, indent=2))
    return 0 if report['ok'] else 1
