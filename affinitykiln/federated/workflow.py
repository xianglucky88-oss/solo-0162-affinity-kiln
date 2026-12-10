"""Observable federated joint-ranking workflow for the library examples."""
from .demo import build_world, build_isolated_site, build_inconsistent_site, centralized_scores
from .calibration import calibrate
from .joint import joint_rank


def run_federated_demo():
    world = build_world()
    user = 'user-2'
    anchor_user = world.sites[world.anchor].local_user(user)
    reference = centralized_scores(world, user)

    healthy = joint_rank(world.sites, world.anchor, anchor_user,
                         count=12, shard_count=4)
    worst_error = max(abs(dict(healthy.ranking)[key] - value)
                      for key, value in reference.items())
    calibration = calibrate(world.sites, world.anchor)

    deficient_sites = dict(world.sites)
    deficient_sites['east'] = build_isolated_site(world, shared_count=world.rank - 1)
    deficient = joint_rank(deficient_sites, world.anchor, anchor_user, count=12)

    incoherent_sites = dict(world.sites)
    incoherent_sites['west'] = build_inconsistent_site(world, 'hub')
    incoherent = joint_rank(incoherent_sites, world.anchor, anchor_user, count=12)

    return {
        'anchor': world.anchor,
        'factor_rank': world.rank,
        'paths': {site: list(path) for site, path in calibration.paths.items()},
        'participating': list(healthy.participating),
        'excluded': [{'site': row.site, 'reason': row.reason, 'detail': row.detail}
                     for row in healthy.excluded],
        'worst_absolute_error': worst_error,
        'top_ranking': [[key, score] for key, score in healthy.ranking[:5]],
        'rank_deficient_case': [
            {'site': row.site, 'reason': row.reason, 'detail': row.detail}
            for row in deficient.excluded],
        'inconsistent_path_case': [
            {'site': row.site, 'reason': row.reason} for row in incoherent.excluded],
    }
