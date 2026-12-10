#!/usr/bin/env python3
"""End-to-end checks for federated same-version joint catalog ranking.

Run from anywhere:  python3 -I tests/test_federated_ranking.py
The script only imports the library; synthetic site data is generated in
memory by the demo builder, so no untrusted files are interpreted.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from affinitykiln.federated import calibrate, joint_rank, SiteView
from affinitykiln.federated.demo import (
    build_world, build_isolated_site, build_inconsistent_site, centralized_scores)
from affinitykiln.federated import coords
from affinitykiln.serving.ranking import rank
from affinitykiln.serving.scoring import user_vector

TOLERANCE = 1e-8


class FederatedRankingTests(unittest.TestCase):
    def setUp(self):
        self.world = build_world()
        self.user = 'user-2'
        # Federated queries are expressed in the anchor site's coordinates.
        self.anchor_user = self.world.sites[self.world.anchor].local_user(self.user)
        self.reference = centralized_scores(self.world, self.user)

    def test_local_scores_survive_coordinate_changes(self):
        """Each re-coordinated site must reproduce its local canonical scores."""
        canonical = self.world.canonical
        for name, view in self.world.sites.items():
            local = view.model
            for user_key in canonical.catalog.users:
                u0 = user_vector(canonical, user_key)
                u_site = coords.map_user(self.world.q_by_site[name], u0)
                for item_key in local.catalog.items:
                    expected = _canonical_score(canonical, user_key, item_key)
                    self.assertAlmostEqual(view.local_score(u_site, item_key),
                                           expected, delta=TOLERANCE)

    def test_calibration_includes_connected_sites(self):
        calibration = calibrate(self.world.sites, self.world.anchor)
        self.assertEqual(set(calibration.included), set(self.world.sites))
        self.assertEqual(calibration.excluded, ())
        # Hub is reached indirectly through its overlap neighbors.
        self.assertIn('hub', calibration.paths)

    def test_joint_scores_match_centralized_model_for_every_sharding(self):
        candidate_sites = tuple(self.world.sites)
        for shard_count in (1, 2, 3, 5, 7):
            result = joint_rank(self.world.sites, self.world.anchor, self.anchor_user,
                                count=50, shard_count=shard_count)
            self.assertEqual(set(result.participating), set(candidate_sites))
            self.assertEqual(result.excluded, ())
            scored = dict(result.ranking)
            for key, expected in self.reference.items():
                self.assertIn(key, scored)
                self.assertAlmostEqual(scored[key], expected, delta=TOLERANCE,
                                       msg=f'{key} shard={shard_count}')

    def test_joint_ranking_matches_reference_order_and_identity_rules(self):
        blocked = ('item-03',)
        available = tuple(key for key in self.reference if key != 'item-09')
        # The canonical user vector against canonical item factors is the
        # coordinate-free reference; scores are invariant under valid changes.
        canonical_user = user_vector(self.world.canonical, self.user)
        expected = rank(self.world.canonical, canonical_user, 6, blocked, available)
        for shard_count in (1, 4):
            result = joint_rank(self.world.sites, self.world.anchor, self.anchor_user,
                                count=6, excluded=blocked, available=available,
                                shard_count=shard_count)
            # Identical ordering; scores may differ only by rounding noise.
            self.assertEqual([key for key, _ in result.ranking],
                             [key for key, _ in expected])
            for (key, got), (_, wanted) in zip(result.ranking, expected):
                self.assertAlmostEqual(got, wanted, delta=TOLERANCE)
            keys = [key for key, _ in result.ranking]
            self.assertEqual(len(keys), len(set(keys)))

    def test_intermediate_site_required_for_reachability(self):
        sites = dict(self.world.sites)
        sites['east'] = build_isolated_site(self.world, shared_count=self.world.rank - 1)
        calibration = calibrate(sites, self.world.anchor)
        excluded = {row.site: row for row in calibration.excluded}
        self.assertIn('east', excluded)
        self.assertEqual(excluded['east'].reason, 'insufficient_overlap')
        result = joint_rank(sites, self.world.anchor, self.anchor_user, 20)
        self.assertNotIn('east', result.participating)
        # Original connected sites still rank at full accuracy.
        scored = dict(result.ranking)
        for key in self.reference:
            if any(view.has_item(key) for view in self.world.sites.values()):
                self.assertAlmostEqual(scored[key], self.reference[key], delta=TOLERANCE)

    def test_inconsistent_overlap_is_excluded_with_reason(self):
        sites = dict(self.world.sites)
        sites['west'] = build_inconsistent_site(self.world, 'hub')
        calibration = calibrate(sites, self.world.anchor)
        excluded = {row.site: row for row in calibration.excluded}
        self.assertIn('west', excluded)
        self.assertIn(excluded['west'].reason,
                      {'transform_mismatch', 'inconsistent_path', 'inconsistent_score'})

    def test_conflicting_scores_drop_only_offending_site(self):
        sites = dict(self.world.sites)
        # A hand-built duplicate of north with one shared item vector altered
        # is internally valid but cannot agree on overlap scores.
        north = sites['north'].model
        rng_state = 808
        perturbed = list(north.factors.items)
        altered_index = 2
        vector = list(perturbed[altered_index])
        vector[0] += 0.6
        perturbed[altered_index] = tuple(vector)
        from affinitykiln.factors import Factors
        rogue_model = _clone(north, Factors(north.factors.users, tuple(perturbed),
                                            north.factors.generation))
        sites['rogue'] = SiteView('rogue', rogue_model)
        result = joint_rank(sites, self.world.anchor, self.anchor_user, 50)
        names = {row.site: row for row in result.excluded}
        self.assertIn('rogue', names)
        self.assertEqual(names['rogue'].reason, 'inconsistent_score')
        self.assertEqual(set(result.participating), set(self.world.sites))
        scored = dict(result.ranking)
        for key, expected in self.reference.items():
            self.assertAlmostEqual(scored[key], expected, delta=TOLERANCE)

    def test_rank_deficient_overlap_raises_inside_transform_fit(self):
        rows_a = tuple((1.0, 0.0) for _ in range(3))
        rows_b = tuple((0.5, 2.0) for _ in range(3))
        with self.assertRaises(coords.RankDeficient):
            coords.fit_edge(rows_a, rows_b)

    def test_transform_composition_round_trip(self):
        dimension = 4
        q_one = build_world(seed=11).q_by_site['north']
        q_two = build_world(seed=22).q_by_site['hub']
        combined = coords.compose(q_one, q_two)
        vector = tuple(0.3 * i - 0.1 for i in range(dimension))
        direct = coords.matvec(q_two, coords.matvec(q_one, vector))
        self.assertTrue(all(abs(a - b) <= TOLERANCE
                            for a, b in zip(direct, coords.matvec(combined, vector))))
        identity = coords.identity(dimension)
        self.assertTrue(all(abs(a - b) <= TOLERANCE
                            for a, b in zip(coords.matvec(coords.inverse(q_one),
                                                          coords.matvec(q_one, vector)), vector)))
        self.assertEqual(len(identity), dimension)

    def test_dimension_and_version_mismatch_are_reported(self):
        from affinitykiln.catalog import Catalog
        from affinitykiln.factors import Factors
        from affinitykiln.serving.model import Model
        base = self.world.canonical
        # Different factor rank on the same item identities.
        slim_items = base.catalog.items[:6]
        low_rank = Factors(tuple((0.1, 0.2) for _ in base.catalog.users),
                           tuple((0.3, -0.4) for _ in slim_items),
                           base.factors.generation)
        sites = dict(self.world.sites)
        sites['slim'] = SiteView('slim', Model(
            Catalog(base.catalog.users, slim_items), low_rank,
            base.confidence, base.ridge))
        result = joint_rank(sites, self.world.anchor, self.anchor_user, 20)
        reasons = {row.site: row.reason for row in result.excluded}
        self.assertEqual(reasons.get('slim'), 'dimension_mismatch')
        self.assertNotIn('slim', result.participating)

        # Same rank but a different model generation cannot be assumed aligned.
        stale_factors = Factors(base.factors.users, base.factors.items,
                                base.factors.generation + 1)
        sites2 = dict(self.world.sites)
        sites2['stale'] = SiteView('stale', Model(
            base.catalog, stale_factors, base.confidence, base.ridge))
        result2 = joint_rank(sites2, self.world.anchor, self.anchor_user, 20)
        reasons2 = {row.site: row.reason for row in result2.excluded}
        self.assertEqual(reasons2.get('stale'), 'version_mismatch')

    def test_each_item_appears_once_and_ties_use_item_identity_order(self):
        result = joint_rank(self.world.sites, self.world.anchor, self.anchor_user,
                            count=50, shard_count=3)
        keys = [key for key, _ in result.ranking]
        self.assertEqual(len(keys), len(set(keys)))
        # Every catalog item across all sites is represented exactly once.
        all_items = set()
        for view in self.world.sites.values():
            all_items.update(view.item_keys())
        self.assertEqual(set(keys), all_items)
        # Tie ordering follows the existing (-score, key) rule.
        for (key_a, score_a), (key_b, score_b) in zip(result.ranking, result.ranking[1:]):
            self.assertTrue(score_a > score_b or
                            (score_a == score_b and key_a < key_b))


def _canonical_score(model, user_key, item_key):
    from affinitykiln.numeric.inner import dot
    user = user_vector(model, user_key)
    item = model.factors.items[model.catalog.items.index(item_key)]
    return dot(user, item)


def _clone(model, factors):
    from affinitykiln.serving.model import Model
    return Model(model.catalog, factors, model.confidence, model.ridge)


if __name__ == '__main__':
    unittest.main(verbosity=2)
