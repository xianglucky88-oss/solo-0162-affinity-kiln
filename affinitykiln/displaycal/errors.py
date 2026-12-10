"""Errors for frozen-score display calibration."""

from __future__ import annotations


class CalibrationError(ValueError):
    """Base class for calibration input and estimation errors."""


class CatalogNotReadyError(CalibrationError):
    """A catalog version or one of its declared shards is unavailable."""

    def __init__(
        self,
        catalog_version: str,
        missing_shards=(),
        role: str = "catalog",
        display_id: str | None = None,
    ):
        self.catalog_version = str(catalog_version)
        self.missing_shards = tuple(missing_shards)
        self.role = role
        self.display_id = None if display_id is None else str(display_id)
        where = f"{role} catalog {self.catalog_version!r}"
        if self.display_id is not None:
            where += f" for display {self.display_id!r}"
        if self.missing_shards:
            detail = "missing shards: " + ", ".join(map(repr, self.missing_shards))
        else:
            detail = "catalog is incomplete"
        super().__init__(f"{where} is not complete: {detail}")


class DisplayValidationError(CalibrationError):
    """A display record violates catalog or quota rules.

    The display identity is always part of the exception so callers can report
    the exact display that failed.
    """

    def __init__(self, display_id: str, reason: str, message: str | None = None, **details):
        self.display_id = str(display_id)
        self.reason = reason
        self.details = details
        text = message or f"display {self.display_id!r} is invalid: {reason}"
        super().__init__(f"{text} (display_id={self.display_id!r}, reason={reason!r})")


class PrefixValidationError(CalibrationError):
    """An online click prefix is illegal or has already reached a terminal cap."""

    def __init__(self, query_id: str, status: str, reason: str, **details):
        self.query_id = str(query_id)
        self.status = status
        self.reason = reason
        self.details = details
        super().__init__(
            f"query {self.query_id!r} has {status}: {reason} "
            f"(query_id={self.query_id!r}, status={status!r})"
        )


class UnestimableCalibrationError(CalibrationError):
    """No caller-provided candidate has a finite training likelihood."""

    def __init__(self, candidate_losses=(), message: str | None = None):
        self.candidate_losses = tuple(candidate_losses)
        super().__init__(message or "no calibration candidate has a finite training likelihood")
