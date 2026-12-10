"""Singular-name alias for :mod:`affinitykiln.sites`.

The implementation of site-resident joint training lives in
:mod:`affinitykiln.sites`; this module re-exports its public API for
callers that prefer ``affinitykiln.site``.
"""
from .sites import (
    EQUIVALENCE_TOLERANCE, BUNDLE_KIND, BUNDLE_FORMAT,
    SiteTrainingError, UnknownSiteError, RoundInProgressError,
    DuplicateContributionError, MixedRoundError, MissingContributionError,
    PublicationError,
    Site, SiteLedger, RoundTicket, RoundContribution,
    CompletedRound, Publication, JointResult, SiteCoordinator, SiteTrainer,
    normalize_sites, merge_ledgers, build_table, exact_partials,
    group_events_by_site, load_sites_dir,
    centralized_rounds, equivalence_report, recheck_batch,
    joint_fit, joint_train, fit_sites, train_sites, run_site_training,
    train_joint_model, train_site_model, joint_session, cli,
)

__all__ = [
    'EQUIVALENCE_TOLERANCE', 'BUNDLE_KIND', 'BUNDLE_FORMAT',
    'SiteTrainingError', 'UnknownSiteError', 'RoundInProgressError',
    'DuplicateContributionError', 'MixedRoundError', 'MissingContributionError',
    'PublicationError',
    'Site', 'SiteLedger', 'RoundTicket', 'RoundContribution',
    'CompletedRound', 'Publication', 'JointResult', 'SiteCoordinator',
    'SiteTrainer', 'normalize_sites', 'merge_ledgers', 'build_table',
    'exact_partials', 'group_events_by_site', 'load_sites_dir',
    'centralized_rounds', 'equivalence_report', 'recheck_batch',
    'joint_fit', 'joint_train', 'fit_sites', 'train_sites',
    'run_site_training', 'train_joint_model', 'train_site_model',
    'joint_session', 'cli',
]
