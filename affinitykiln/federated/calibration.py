"""Recover coordinate relationships and decide which sites can be merged.

Overlapping catalog items are the only shared evidence.  For every pair of
sites the item transform is fitted directly; when an overlap is too weak to
determine the transform the edge is rejected.  Transforms then propagate
along overlap paths through intermediate sites, and sites reachable by
inconsistent paths are reported as unmergeable instead of silently ranked
from incompatible scores.
"""
from dataclasses import dataclass
from collections import deque
from . import coords


@dataclass(frozen=True)
class Exclusion:
    site: str
    reason: str
    detail: str


@dataclass(frozen=True)
class Edge:
    a: str
    b: str
    overlap: tuple
    q_ab: tuple
    residual: float


@dataclass(frozen=True)
class Calibration:
    anchor: str
    rank: int
    included: tuple
    excluded: tuple
    edges: tuple
    paths: dict
    transforms: dict
    residuals: dict

    def transform_to_anchor(self, site):
        return self.transforms[site]


def _candidate_edges(sites, fit_tolerance, invalid):
    """Fit every directly overlapping pair in both directions."""
    accepted = {}
    # site -> list of (overlap size, reason, detail); strongest evidence wins.
    site_failures = {}
    pair_failures = {}

    def record_failure(site, overlap_size, reason, detail):
        site_failures.setdefault(site, []).append((overlap_size, reason, detail))

    names = sorted(sites)
    for position, a_name in enumerate(names):
        for b_name in names[position + 1:]:
            view_a, view_b = sites[a_name], sites[b_name]
            # Mismatched sites never act as intermediates on a usable path.
            if a_name in invalid or b_name in invalid:
                continue
            shared = view_a.shared_items(view_b)
            pair = tuple(sorted((a_name, b_name)))
            if len(shared) < view_a.rank:
                detail = (f'{len(shared)} shared items cannot determine a '
                          f'{view_a.rank}x{view_a.rank} transform between {a_name} and {b_name}')
                record_failure(a_name, len(shared), 'insufficient_overlap',
                               f'overlap with {b_name} has {len(shared)} items, need {view_a.rank}')
                record_failure(b_name, len(shared), 'insufficient_overlap',
                               f'overlap with {a_name} has {len(shared)} items, need {view_b.rank}')
                pair_failures[pair] = ('insufficient_overlap', detail)
                continue
            rows_a = view_a.overlap_vectors(shared)
            rows_b = view_b.overlap_vectors(shared)
            try:
                q_ab = coords.fit_edge(rows_a, rows_b)
                q_ba = coords.fit_edge(rows_b, rows_a)
            except coords.RankDeficient:
                detail = (f'overlap between {a_name} and {b_name} ({len(shared)} items) is '
                          f'rank deficient in the factor space')
                record_failure(a_name, len(shared), 'insufficient_overlap', detail)
                record_failure(b_name, len(shared), 'insufficient_overlap', detail)
                pair_failures[pair] = ('insufficient_overlap', detail)
                continue
            residual_ab = coords.edge_residual(q_ab, rows_a, rows_b)
            residual_ba = coords.edge_residual(q_ba, rows_b, rows_a)
            if residual_ab > fit_tolerance or residual_ba > fit_tolerance:
                detail = (f'overlap between {a_name} and {b_name} is not a single invertible '
                          f'change (residual {max(residual_ab, residual_ba):.3e} > {fit_tolerance:.0e})')
                record_failure(a_name, len(shared), 'transform_mismatch', detail)
                record_failure(b_name, len(shared), 'transform_mismatch', detail)
                pair_failures[pair] = ('transform_mismatch', detail)
                continue
            accepted[(a_name, b_name)] = Edge(a_name, b_name, tuple(shared), q_ab, residual_ab)
            accepted[(b_name, a_name)] = Edge(b_name, a_name, tuple(shared), q_ba, residual_ba)
    failures = {site: max(records, key=lambda row: row[0])[1:]
                for site, records in site_failures.items()}
    return accepted, failures, pair_failures


def _adjacency(edges):
    graph = {}
    for (a_name, b_name), edge in edges.items():
        graph.setdefault(a_name, set()).add(b_name)
        graph.setdefault(b_name, set())
    return graph


def _all_simple_paths(graph, source, target, cap=64):
    """Enumerate bounded simple paths so alternate checks can be compared."""
    paths = []
    stack = [(source, (source,))]
    while stack and len(paths) < cap:
        node, path = stack.pop()
        for neighbor in sorted(graph.get(node, ())):
            if neighbor in path:
                continue
            new_path = path + (neighbor,)
            if neighbor == target:
                paths.append(new_path)
            else:
                stack.append((neighbor, new_path))
    return paths


def _compose_path(edges, path):
    transform = None
    maximum_residual = 0.0
    for a_name, b_name in zip(path, path[1:]):
        edge = edges[(a_name, b_name)]
        maximum_residual = max(maximum_residual, edge.residual)
        transform = edge.q_ab if transform is None else coords.compose(transform, edge.q_ab)
    return transform, maximum_residual


def calibrate(sites, anchor, fit_tolerance=1e-9, transform_tolerance=1e-8):
    """Build the coordinate map from the anchor to every reachable site."""
    if anchor not in sites:
        raise ValueError('unknown anchor site')
    rank = sites[anchor].rank
    excluded = {}

    def exclude(site, reason, detail):
        if site != anchor and site not in excluded:
            excluded[site] = Exclusion(site, reason, detail)

    for name, view in sites.items():
        if view.rank != rank:
            exclude(name, 'dimension_mismatch',
                    f'site {name} factor rank {view.rank} != anchor rank {rank}')
        if view.version != sites[anchor].version:
            exclude(name, 'version_mismatch',
                    f'site {name} model version {view.version} != anchor {sites[anchor].version}')

    edges, edge_failures, _ = _candidate_edges(
        sites, fit_tolerance, invalid={name for name in sites if name in excluded})
    graph = _adjacency(edges)
    reachable = set()
    queue = deque([anchor])
    while queue:
        node = queue.popleft()
        if node in reachable:
            continue
        reachable.add(node)
        queue.extend(graph.get(node, set()) - reachable)

    transforms = {anchor: coords.identity(rank)}
    paths = {anchor: (anchor,)}
    residuals = {anchor: 0.0}
    for name in sites:
        if name == anchor or name in excluded:
            continue
        if name not in reachable:
            reason, detail = edge_failures.get(name, ('unreachable',
                                                       'no overlap path reaches the anchor through calibrated sites'))
            exclude(name, reason, detail)
            continue
        candidates = _all_simple_paths(graph, anchor, name)
        derived = [(_compose_path(edges, path), path) for path in candidates]
        reference_transform, reference_residual = derived[0][0]
        reference_path = derived[0][1]
        inconsistent = False
        worst_gap = 0.0
        for (candidate_transform, candidate_residual), path in derived[1:]:
            gap = coords.matrix_gap(reference_transform, candidate_transform)
            worst_gap = max(worst_gap, gap)
            if gap > transform_tolerance:
                inconsistent = True
        if inconsistent:
            exclude(name, 'inconsistent_path',
                    f'overlap paths to {name} disagree by {worst_gap:.3e}; '
                    f'reference path {" -> ".join(reference_path)}')
            continue
        transforms[name] = reference_transform
        paths[name] = reference_path
        residuals[name] = max(reference_residual,
                              max((res for (_, res), _ in derived), default=0.0))

    included = tuple(name for name in sites if name not in excluded)
    return Calibration(anchor=anchor, rank=rank, included=included,
                       excluded=tuple(excluded[name] for name in sites if name in excluded),
                       edges=tuple(edge for key, edge in edges.items() if key[0] < key[1]),
                       paths=paths, transforms=transforms, residuals=residuals)
