"""Alias module for :mod:`affinitykiln.displaycal`."""

from __future__ import annotations

from .displaycal import *  # noqa: F401,F403
from .displaycal import __all__ as _all
from .displaycal.cli import main

__all__ = [*_all, "main"]
