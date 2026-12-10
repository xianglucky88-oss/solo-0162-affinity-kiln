"""Alternative entry-point name for the site-partitioned joint trainer.

Implementation and protocol live in :mod:`affinitykiln.sites`.
"""
from .sites import *  # noqa: F401,F403
from .sites import (
    SiteCoordinator,
    joint_fit,
    SiteTrainer,
    joint_train,
    run_site_training,
)

site_joint_fit = joint_fit
train_site_partitions = joint_fit

__all__ = [name for name in globals() if not name.startswith('_')]
