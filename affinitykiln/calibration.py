"""Compatibility entry point for display temperature/stop calibration.

The implementation lives in :mod:`affinitykiln.displaycal`.  This module re-exports
the public API so callers can use either::

    from affinitykiln.calibration import fit_calibration
    from affinitykiln.displaycal import fit_calibration
"""

from __future__ import annotations

from .displaycal import *  # noqa: F401,F403
from .displaycal.cli import main
from .displaycal import __all__ as _display_all

__all__ = [*_display_all, "main"]
