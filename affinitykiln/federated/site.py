"""Site-local model boundary for cross-site catalog ranking.

A :class:`SiteView` owns the complete versioned model and keeps it local:
federated calibration only reads item vectors for explicitly shared item
identities, and ranking accepts a user vector already expressed in this
site's coordinates rather than exporting the factor table.
"""
from dataclasses import dataclass
from ..numeric.inner import dot
from ..serving.scoring import score


@dataclass(frozen=True)
class SiteView:
    site: str
    model: object

    @property
    def version(self):
        return self.model.factors.generation

    @property
    def rank(self):
        return self.model.factors.rank

    def item_keys(self):
        return frozenset(self.model.catalog.items)

    def has_item(self, key):
        return key in self.model.catalog.items

    def has_user(self, key):
        return key in self.model.catalog.users

    def local_user(self, key):
        """Read a user vector in this site's coordinates; stays on site."""
        index = self.model.catalog.users.index(key)
        return self.model.factors.users[index]

    def item_vector(self, key):
        index = self.model.catalog.items.index(key)
        return self.model.factors.items[index]

    def shared_items(self, other):
        """Identities carried by both sites establish the overlap."""
        return tuple(sorted(self.item_keys() & other.item_keys()))

    def overlap_vectors(self, keys):
        """Export the local vectors of shared items only, never the catalog."""
        return tuple(self.item_vector(key) for key in keys)

    def local_score(self, user_vector, key):
        """Score one known item against an externally supplied user vector."""
        index = self.model.catalog.items.index(key)
        return dot(user_vector, self.model.factors.items[index])

    def score_catalog(self, user_vector, shard=None):
        """Score the full local catalog, optionally restricted to one shard.

        Sharding never changes an individual score; results are returned in
        stable catalog order so merge order cannot perturb the ranking.
        """
        keys = self.model.catalog.items
        if shard is not None:
            shard_index, shard_count = shard
            keys = tuple(key for position, key in enumerate(keys)
                         if position % shard_count == shard_index)
        return tuple((key, dot(user_vector, self.item_vector(key))) for key in keys)

    def score_catalog_shards(self, user_vector, shard_count):
        """Run the local catalog as independent shards in a chosen sequence."""
        collected = []
        for shard_index in range(shard_count):
            collected.extend(self.score_catalog(user_vector, (shard_index, shard_count)))
        return tuple(collected)
