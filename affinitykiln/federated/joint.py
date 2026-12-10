"""Joint catalog ranking while every full model remains on its own site.

The anchor contributes a user vector in anchor coordinates.  Each included
site receives that vector transformed into its own coordinates and scores its
complete local catalog without exporting any factor table.  Returned scores
are anchor-coordinate scores, hence directly comparable; overlapping items
must agree across every site that holds them.  The final ranking reuses the
existing exclusion, tie ordering and item identity rules, and each item
identity appears at most once.
"""
from dataclasses import dataclass
from heapq import nsmallest
from . import coords
from .calibration import calibrate, Exclusion


@dataclass(frozen=True)
class JointRanking:
    anchor: str
    ranking: tuple
    participating: tuple
    excluded: tuple
    score_conflicts: tuple
    shard_count: int


def _ordered_sites(sites, calibration):
    return [name for name in sorted(sites) if name in calibration.included]


def _verify_overlaps(sites, name, view, user_vector, seen_scores, tolerance):
    """Compare this site's overlap scores against sites already collected."""
    conflicts = []
    for other_name, other_scores in seen_scores.items():
        shared = view.shared_items(sites[other_name])
        for key in shared:
            local = view.local_score(user_vector, key)
            if abs(local - other_scores[key]) > tolerance:
                conflicts.append((key, other_name, name, other_scores[key], local))
    return conflicts


def joint_rank(sites, anchor, anchor_user, count, excluded=(), available=None,
               shard_count=1, score_tolerance=1e-8, fit_tolerance=1e-9,
               transform_tolerance=1e-8):
    """Produce one cross-site ranking and a full participation report."""
    if count < 0:
        raise ValueError('negative requested count')
    calibration = calibrate(sites, anchor, fit_tolerance, transform_tolerance)
    blocked = set(excluded)
    allowed = None if available is None else set(available)
    order = _ordered_sites(sites, calibration)
    dropped = {row.site: row for row in calibration.excluded}
    conflict_report = []

    # A score-level conflict means a pair of sites cannot share this ranking.
    # Drop the later (deterministically ordered) site and rerun the collection
    # so every retained score is mutually consistent.
    for _ in range(len(order) + 1):
        active = [name for name in order if name not in dropped]
        seen_scores = {}
        collected = []
        next_conflicts = []
        for name in active:
            view = sites[name]
            # Every site, the anchor included, scores in its own coordinates.
            user_here = coords.map_user(calibration.transforms[name], anchor_user)
            conflicts = _verify_overlaps(sites, name, view, user_here,
                                         seen_scores, score_tolerance)
            if conflicts:
                if name == anchor:
                    raise ArithmeticError('anchor site produced an inconsistent overlap score')
                next_conflicts.extend(conflicts)
                detail = '; '.join(
                    f'item {key}: {left}={left_score:.12g} vs {right}={right_score:.12g}'
                    for key, left, right, left_score, right_score in conflicts)
                dropped[name] = Exclusion(name, 'inconsistent_score',
                                          f'scores disagree on overlap items ({detail})')
                break
            scored = view.score_catalog_shards(user_here, shard_count) if shard_count > 1 \
                else view.score_catalog(user_here)
            seen_scores[name] = dict(scored)
            collected.extend((name, key, score) for key, score in scored)
        if not next_conflicts:
            conflict_report = []
            break
        conflict_report = next_conflicts

    merged = {}
    for name, key, value in collected:
        if key in blocked or (allowed is not None and key not in allowed):
            continue
        if key in merged:
            if abs(merged[key] - value) > score_tolerance:
                # Already guarded by pair verification; keep the rule explicit.
                raise ArithmeticError(f'item {key} carries inconsistent merged scores')
            continue
        merged[key] = value

    ranking = tuple(nsmallest(count, merged.items(), key=lambda item: (-item[1], item[0])))
    participating = tuple(name for name in order if name not in dropped)
    return JointRanking(anchor=anchor, ranking=ranking, participating=participating,
                        excluded=tuple(dropped[name] for name in sorted(dropped)),
                        score_conflicts=tuple(conflict_report), shard_count=shard_count)
