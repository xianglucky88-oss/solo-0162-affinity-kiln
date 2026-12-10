"""Build synthetic same-version sites that differ only by coordinate changes.

The canonical model is scored centrally as the ground truth.  Every derived
site applies one invertible matrix ``Q`` to its item vectors and the matching
``Q^{-T}`` to its user vectors, so local dot products remain identical while
the coordinates (and therefore raw cross-site factor values) differ.
"""
from dataclasses import dataclass
from ..catalog import Catalog
from ..confidence import Confidence
from ..factors import Factors
from ..numeric.inner import dot
from ..serving.model import Model
from .site import SiteView
from . import coords


@dataclass(frozen=True)
class World:
    canonical: Model
    sites: dict
    anchor: str
    q_by_site: dict

    @property
    def rank(self):
        return self.canonical.factors.rank


def random_invertible(rng, dimension, anisotropic=False):
    """Deterministic invertible matrix, optionally with unequal axis scaling."""
    matrix = [[rng.uniform(-1.0, 1.0) for _ in range(dimension)] for _ in range(dimension)]
    for i in range(dimension):
        matrix[i][i] += 3.0 + 0.4 * i
    if anisotropic:
        scales = [1.0 + 1.7 * (i + 1) for i in range(dimension)]
        matrix = [[matrix[i][j] * scales[i] for j in range(dimension)] for i in range(dimension)]
    return tuple(tuple(row) for row in matrix)


def _apply_coordinate_change(model, q_item):
    """Apply ``v <- Q v`` to items and the score-preserving ``u <- Q^{-T} u``."""
    q_inv = coords.inverse(q_item)
    dimension = len(q_item)
    q_inv_t = tuple(tuple(q_inv[j][i] for j in range(dimension)) for i in range(dimension))
    items = tuple(coords.matvec(q_item, vector) for vector in model.factors.items)
    users = tuple(coords.matvec(q_inv_t, vector) for vector in model.factors.users)
    return Factors(users, items, model.factors.generation)


def build_world(seed=20261210, dimension=4, generation=7):
    rng = _Lcg(seed)
    users = tuple(f'user-{i}' for i in range(6))
    items = tuple(f'item-{i:02d}' for i in range(12))

    def vector():
        return tuple(rng.uniform(-1.0, 1.0) for _ in range(dimension))

    factors = Factors(tuple(vector() for _ in users),
                      tuple(vector() for _ in items), generation)
    canonical = Model(Catalog(users, items), factors, Confidence(2.0, False), 0.2)

    catalogs = {
        # Adjacent sites share at least ``dimension`` items so their overlap
        # spans the factor space; south reaches the anchor only through hub.
        'north': tuple(items[:9]),
        'hub': tuple(items[5:]),
        'south': tuple(items[8:]),
    }
    q_by_site = {}
    sites = {}
    for index, (name, local_items) in enumerate(catalogs.items()):
        q_item = random_invertible(rng, dimension, anisotropic=(index == 1))
        q_by_site[name] = q_item
        local_factors = _apply_coordinate_change(canonical, q_item)
        kept = [items.index(key) for key in local_items]
        local = Model(
            Catalog(users, local_items),
            Factors(local_factors.users, tuple(local_factors.items[i] for i in kept), generation),
            Confidence(2.0, False), 0.2)
        sites[name] = SiteView(name, local)
    return World(canonical=canonical, sites=sites, anchor='north', q_by_site=q_by_site)


class _Lcg:
    def __init__(self, seed):
        self.state = seed & 0xFFFFFFFF

    def uniform(self, low, high):
        # Numerical Recipes LCG, enough for deterministic test data.
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return low + (high - low) * (self.state / 4294967296.0)


def build_isolated_site(world, name='east', shared_count=1):
    """A coordinate-correct site whose overlap cannot span the factor space."""
    dimension = world.canonical.factors.rank
    q_item = random_invertible(_Lcg(991 + dimension), dimension)
    changed = _apply_coordinate_change(world.canonical, q_item)
    canonical_items = world.canonical.catalog.items
    local_items = canonical_items[:shared_count] + tuple(
        f'{name}-exclusive-{i}' for i in range(4))
    kept = [canonical_items.index(key) for key in canonical_items[:shared_count]]
    fresh = [tuple(_Lcg(700 + i).uniform(-1, 1) for _ in range(dimension))
             for i in range(len(local_items) - len(kept))]
    item_factors = tuple(changed.items[i] for i in kept) + tuple(fresh)
    model = Model(Catalog(world.canonical.catalog.users, local_items),
                  Factors(changed.users, item_factors, world.canonical.factors.generation),
                  Confidence(2.0, False), 0.2)
    return SiteView(name, model)


def build_inconsistent_site(world, reference_site, name='west'):
    """A site whose overlap looks linear but is not one coherent transform."""
    reference = world.sites[reference_site].model
    dimension = reference.factors.rank
    rng = _Lcg(4242)
    perturbed_items = []
    for vector in reference.factors.items:
        perturbed = list(vector)
        perturbed[rng.state % dimension] += 0.35
        perturbed_items.append(tuple(perturbed))
    model = Model(Catalog(reference.catalog.users, reference.catalog.items),
                  Factors(reference.factors.users, tuple(perturbed_items),
                          reference.factors.generation),
                  Confidence(2.0, False), 0.2)
    return SiteView(name, model)


def centralized_scores(world, user_key):
    """Reference scores from the untouched canonical model in one place."""
    model = world.canonical
    index = model.catalog.users.index(user_key)
    user = model.factors.users[index]
    return {key: dot(user, vector)
            for key, vector in zip(model.catalog.items, model.factors.items)}
