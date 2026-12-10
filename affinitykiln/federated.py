"""Federated/site-partitioned joint training aliases.

The implementation lives in :mod:`affinitykiln.sites`; this module provides
the alternative vocabulary used by the site-coordination workflow.
"""
from .sites import (
    EQUIVALENCE_TOLERANCE,
    Site,
    SiteLedger,
    RoundTicket,
    RoundContribution,
    CompletedRound,
    Publication,
    JointResult,
    SiteCoordinator,
    SiteTrainingError,
    UnknownSiteError,
    RoundInProgressError,
    DuplicateContributionError,
    MixedRoundError,
    MissingContributionError,
    PublicationError,
    normalize_sites,
    merge_ledgers,
    build_table,
    group_events_by_site,
    load_sites_dir,
    centralized_rounds,
    equivalence_report,
    recheck_batch,
    joint_fit,
    fit_sites,
    train_sites,
    cli,
)

FederatedCoordinator = SiteCoordinator
federated_fit = joint_fit
site_partition_fit = joint_fit

__all__ = [
    'EQUIVALENCE_TOLERANCE',
    'Site', 'SiteLedger', 'RoundTicket', 'RoundContribution',
    'CompletedRound', 'Publication', 'JointResult', 'SiteCoordinator',
    'FederatedCoordinator', 'joint_fit', 'federated_fit', 'site_partition_fit',
    'fit_sites', 'train_sites', 'SiteTrainingError', 'UnknownSiteError',
    'RoundInProgressError', 'DuplicateContributionError', 'MixedRoundError',
    'MissingContributionError', 'PublicationError',
    'normalize_sites', 'merge_ledgers', 'build_table', 'group_events_by_site',
    'load_sites_dir', 'centralized_rounds', 'equivalence_report',
    'recheck_batch', 'cli',
]
