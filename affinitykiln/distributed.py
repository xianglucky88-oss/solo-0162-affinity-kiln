"""Distributed/site-federated vocabulary alias for :mod:`affinitykiln.sites`."""
from .sites import *  # noqa: F401,F403
from .sites import SiteCoordinator, joint_fit

DistributedSiteCoordinator = SiteCoordinator
distributed_joint_fit = joint_fit
federated_joint_fit = joint_fit

__all__ = [name for name in globals() if not name.startswith('_')]
