"""Frozen-score temperature/stop-weight calibration for display logs.

Public entry points are intentionally explicit and JSON-friendly:

* :func:`fit_calibration` selects a finite candidate combination.
* :func:`display_log_probability` scores one display set plus end reason.
* :func:`next_step_probabilities` serves an ongoing legal prefix.
* :func:`run_calibration_task` runs the complete train/holdout/online JSON task.
"""

from __future__ import annotations

from .batch import (
    CalibrationFit,
    CandidateLoss,
    HoldoutEvaluation,
    LogicalBatch,
    assemble_logical_batch,
    fit_calibration,
    merge_rules,
    query_next_step,
    run_calibration_task,
    score_holdout,
)
from .engine import (
    DisplayScore,
    NextStepReport,
    PreparedDisplay,
    display_log_probability,
    eligible_items,
    next_step_probabilities,
    prepare_display,
    softmax_distribution,
)
from .errors import (
    CalibrationError,
    CatalogNotReadyError,
    DisplayValidationError,
    PrefixValidationError,
    UnestimableCalibrationError,
)
from .schema import (
    ACTIVE_STOP,
    PAGE_CAP,
    Candidate,
    DisplayRecord,
    Rules,
    ScoreCatalog,
    parse_candidate,
    parse_candidates,
    parse_catalog,
    parse_display,
    parse_records,
    parse_rules,
)

__all__ = [
    "ACTIVE_STOP",
    "PAGE_CAP",
    "CalibrationError",
    "CalibrationFit",
    "Candidate",
    "CandidateLoss",
    "CatalogNotReadyError",
    "DisplayRecord",
    "DisplayScore",
    "DisplayValidationError",
    "HoldoutEvaluation",
    "LogicalBatch",
    "NextStepReport",
    "PrefixValidationError",
    "Rules",
    "ScoreCatalog",
    "UnestimableCalibrationError",
    "assemble_logical_batch",
    "calibrate",
    "display_log_probability",
    "eligible_items",
    "evaluate_holdout",
    "fit_calibration",
    "merge_rules",
    "next_probabilities",
    "next_step_probabilities",
    "parse_candidate",
    "parse_candidates",
    "parse_catalog",
    "parse_display",
    "parse_records",
    "parse_rules",
    "prepare_display",
    "query_next_step",
    "run_calibration_task",
    "score_display",
    "score_display_log_probability",
    "score_holdout",
    "softmax_distribution",
    "solve",
    "solve_calibration_task",
    "train_calibration",
]

# Short aliases for common caller-facing names.
calibrate = fit_calibration
train_calibration = fit_calibration
select_calibration = fit_calibration
solve_calibration_task = run_calibration_task
solve = run_calibration_task
score_display = display_log_probability
score_display_log_probability = display_log_probability
next_probabilities = next_step_probabilities
evaluate_holdout = score_holdout

