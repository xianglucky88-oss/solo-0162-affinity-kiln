"""Batch fitting, holdout scoring, shard assembly and JSON task orchestration."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .engine import DisplayScore, NextStepReport, display_log_probability, next_step_probabilities
from .errors import CalibrationError, UnestimableCalibrationError
from .schema import (
    Candidate,
    DisplayRecord,
    Rules,
    ScoreCatalog,
    parse_candidates,
    parse_catalog,
    parse_records,
    parse_rules,
)


@dataclass(frozen=True)
class CandidateLoss:
    index: int
    candidate: Candidate
    nll: float
    finite: bool
    log_probabilities: tuple[float, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "temperature": self.candidate.temperature,
            "stop_weight": self.candidate.stop_weight,
            "raw_stop": self.candidate.raw_stop,
            "stop_parameterization": self.candidate.parameterization,
            "stop_logit": self.candidate.stop_logit,
            "training_nll": self.nll,
            "finite": self.finite,
            "log_probabilities": list(self.log_probabilities),
        }


@dataclass(frozen=True)
class LogicalBatch:
    records: tuple[DisplayRecord, ...]
    shard_ids: tuple[str, ...] = ()
    declared_shards: tuple[str, ...] = ()


def assemble_logical_batch(source: Any) -> LogicalBatch:
    """Flatten record shards and make concatenation/order canonical at scoring.

    A shard may be ``{"shard_id": "...", "records": [...]}``.  A plain list of
    records is also accepted.  Duplicate shard declarations are checked only
    when the caller explicitly declares a shard roster.
    """
    if isinstance(source, LogicalBatch):
        return source
    if isinstance(source, Sequence) and not isinstance(source, (str, bytes, bytearray, Mapping)):
        return LogicalBatch(tuple(parse_records(source)))
    data = source if isinstance(source, Mapping) else {}
    raw_shards = data.get("shards", data.get("record_shards"))
    declared = tuple(str(x) for x in (data.get("declared_shards") or data.get("shard_ids") or ()))

    if isinstance(raw_shards, Sequence) and not isinstance(raw_shards, (str, bytes, bytearray)):
        records: list[DisplayRecord] = []
        shard_ids: list[str] = []
        for position, shard in enumerate(raw_shards):
            if isinstance(shard, Mapping) and any(key in shard for key in ("records", "displays", "logs", "events")):
                sid = str(shard.get("shard_id") or shard.get("id") or shard.get("name") or f"shard-{position}")
                shard_ids.append(sid)
                records.extend(parse_records(shard))
            else:
                shard_ids.append(f"shard-{position}")
                records.extend(parse_records(shard))
        missing = [sid for sid in declared if sid not in shard_ids]
        if missing:
            raise CalibrationError(f"declared record shard(s) missing from logical batch: {missing}")
        return LogicalBatch(tuple(records), tuple(shard_ids), declared)

    records = parse_records(data)
    return LogicalBatch(records, declared_shards=declared)


def merge_rules(base: Rules | Mapping[str, Any] | None, extra: Rules | Mapping[str, Any] | None) -> Rules:
    base_rules = base if isinstance(base, Rules) else parse_rules(base)
    extra_rules = extra if isinstance(extra, Rules) else parse_rules(extra)
    return Rules(
        page_cap=extra_rules.page_cap if extra_rules.page_cap is not None else base_rules.page_cap,
        group_limits={**base_rules.group_limits, **extra_rules.group_limits},
        item_groups={**base_rules.item_groups, **extra_rules.item_groups},
    )


@dataclass(frozen=True)
class HoldoutEvaluation:
    scores: tuple[DisplayScore, ...]
    log_probabilities: Mapping[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "log_probabilities": dict(self.log_probabilities),
            "display_scores": [score.to_dict() for score in self.scores],
        }


@dataclass(frozen=True)
class CalibrationFit:
    selected: Candidate
    selected_index: int
    training_nll: float
    candidate_losses: tuple[CandidateLoss, ...]
    train_catalog: ScoreCatalog
    rules: Rules
    training_records: tuple[DisplayRecord, ...]
    training_scores: tuple[DisplayScore, ...]

    def score_holdout(
        self,
        holdout: Any,
        holdout_catalog: ScoreCatalog | Mapping[str, Any],
        holdout_rules: Rules | Mapping[str, Any] | None = None,
    ) -> HoldoutEvaluation:
        batch = assemble_logical_batch(holdout)
        catalog = holdout_catalog if isinstance(holdout_catalog, ScoreCatalog) else parse_catalog(holdout_catalog, "holdout")
        rules = merge_rules(self.rules, holdout_rules)
        ordered = sorted(batch.records, key=lambda record: record.display_id)
        scores = tuple(display_log_probability(record, self.selected, catalog, rules) for record in ordered)
        return HoldoutEvaluation(scores, {score.display_id: score.log_probability for score in scores})

    def next_step(
        self,
        query: Any,
        online_catalog: ScoreCatalog | Mapping[str, Any],
        online_rules: Rules | Mapping[str, Any] | None = None,
    ) -> NextStepReport:
        record = query if isinstance(query, DisplayRecord) else parse_records({"queries": [query]}, query=True)[0]
        catalog = online_catalog if isinstance(online_catalog, ScoreCatalog) else parse_catalog(online_catalog, "online")
        rules = merge_rules(self.rules, online_rules)
        return next_step_probabilities(record, self.selected, catalog, rules)

    def next_steps(
        self,
        queries: Any,
        online_catalog: ScoreCatalog | Mapping[str, Any],
        online_rules: Rules | Mapping[str, Any] | None = None,
    ) -> tuple[NextStepReport, ...]:
        batch = assemble_logical_batch({"queries": queries} if not isinstance(queries, (Sequence, Mapping)) else queries)
        # assemble_logical_batch understands a mapping with queries through parse_records.
        records = tuple(parse_records(batch.records if batch.records else queries, query=True))
        catalog = online_catalog if isinstance(online_catalog, ScoreCatalog) else parse_catalog(online_catalog, "online")
        rules = merge_rules(self.rules, online_rules)
        return tuple(next_step_probabilities(record, self.selected, catalog, rules) for record in records)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": "estimated",
            "selected_index": self.selected_index,
            "selected": candidate_to_dict(self.selected),
            "training_nll": self.training_nll,
            "candidate_losses": [loss.to_dict() for loss in self.candidate_losses],
            "training_log_probabilities": {
                score.display_id: score.log_probability for score in self.training_scores
            },
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)


def candidate_to_dict(candidate: Candidate) -> dict[str, Any]:
    return {
        "index": candidate.index,
        "temperature": candidate.temperature,
        "stop_weight": candidate.stop_weight,
        "raw_stop": candidate.raw_stop,
        "stop_parameterization": candidate.parameterization,
        "stop_logit": candidate.stop_logit,
    }


def fit_calibration(
    training: Any,
    candidates: Any,
    train_catalog: ScoreCatalog | Mapping[str, Any],
    rules: Rules | Mapping[str, Any] | None = None,
    *,
    stop_parameterization: str = "weight",
) -> CalibrationFit:
    """Select the earliest minimum equal-display-weight training NLL candidate."""
    candidate_grid = parse_candidates(candidates, stop_parameterization=stop_parameterization)
    batch = assemble_logical_batch(training)
    if not batch.records:
        raise CalibrationError("training batch contains no displays")
    catalog = train_catalog if isinstance(train_catalog, ScoreCatalog) else parse_catalog(train_catalog, "training")
    base_rules = parse_rules(rules)

    ordered_records = sorted(batch.records, key=lambda record: record.display_id)
    losses: list[CandidateLoss] = []
    score_cache: dict[int, tuple[DisplayScore, ...]] = {}

    for index, candidate in enumerate(candidate_grid):
        candidate_with_index = Candidate(
            candidate.temperature, candidate.stop_weight, index=index,
            parameterization=candidate.parameterization, raw_stop=candidate.raw_stop,
        )
        scores = tuple(
            display_log_probability(record, candidate_with_index, catalog, base_rules)
            for record in ordered_records
        )
        logs = tuple(score.log_probability for score in scores)
        finite = bool(logs) and all(math.isfinite(value) for value in logs)
        nll = -math.fsum(logs) / len(logs) if finite else float("inf")
        losses.append(CandidateLoss(index, candidate_with_index, nll, finite, logs))
        score_cache[index] = scores

    finite_losses = [loss for loss in losses if math.isfinite(loss.nll)]
    if not finite_losses:
        raise UnestimableCalibrationError(losses)

    # Strict comparison in caller order makes an exact tie choose the earliest.
    best = finite_losses[0]
    for loss in finite_losses[1:]:
        if loss.nll < best.nll:
            best = loss
    selected = best.candidate
    training_scores = score_cache[best.index]
    return CalibrationFit(
        selected=selected,
        selected_index=best.index,
        training_nll=best.nll,
        candidate_losses=tuple(losses),
        train_catalog=catalog,
        rules=base_rules,
        training_records=ordered_records,
        training_scores=training_scores,
    )


def _role_block(task: Mapping[str, Any], role: str) -> Mapping[str, Any]:
    block = task.get(role)
    if isinstance(block, Mapping):
        return block
    if isinstance(block, Sequence) and not isinstance(block, (str, bytes, bytearray)):
        return {"records": block}
    return {}


def _role_catalog(task: Mapping[str, Any], block: Mapping[str, Any], role: str) -> ScoreCatalog:
    raw = block.get("catalog") or block.get("catalog_data")
    if raw is None:
        catalogs = task.get("catalogs")
        if isinstance(catalogs, Mapping):
            raw = catalogs.get(role)
    if raw is None:
        raw = task.get(f"{role}_catalog") or task.get("catalog")
    if raw is None:
        raise CalibrationError(f"missing {role} catalog with version and declared shards")
    return parse_catalog(raw, role=role)


def _role_records(block: Mapping[str, Any], role: str) -> tuple[DisplayRecord, ...]:
    for key in ("records", "displays", "logs", "events", "queries"):
        if key in block and block[key] is not None:
            return assemble_logical_batch(block[key] if key == "queries" else {**block, key: block[key]}).records
    if "shards" in block:
        return assemble_logical_batch(block).records
    for key in (f"{role}_records", f"{role}_displays", f"{role}_logs"):
        # Top-level fallback is handled by caller when block is the role section.
        if key in block:
            return parse_records(block[key])
    return ()


def score_holdout(
    fit: CalibrationFit,
    holdout: Any,
    holdout_catalog: ScoreCatalog | Mapping[str, Any],
    holdout_rules: Rules | Mapping[str, Any] | None = None,
) -> HoldoutEvaluation:
    """Functional alias for :meth:`CalibrationFit.score_holdout`."""
    return fit.score_holdout(holdout, holdout_catalog, holdout_rules)


def query_next_step(
    fit: CalibrationFit,
    query: Any,
    online_catalog: ScoreCatalog | Mapping[str, Any],
    online_rules: Rules | Mapping[str, Any] | None = None,
) -> NextStepReport:
    """Functional alias for :meth:`CalibrationFit.next_step`."""
    return fit.next_step(query, online_catalog, online_rules)


def run_calibration_task(task: Mapping[str, Any], *, raise_on_unestimable: bool = True) -> dict[str, Any]:
    """Run training selection, holdout publication and online prefix queries.

    The JSON task shape is intentionally tolerant.  Minimal form::

        {
          "candidates": [[1.0, 1.0], [0.5, 2.0]],
          "rules": {"page_cap": 5, "group_limits": {"g1": 1}},
          "training": {"catalog": {"version": "v1", "scores": {...}},
                       "records": [...]},
          "holdout":  {"catalog": {"version": "v1-h", "scores": {...}},
                       "records": [...]},
          "online":   {"catalog": {"version": "v1-o", "scores": {...}},
                       "queries": [...]}
        }
    """
    task = dict(task)
    candidate_raw = task.get("candidates", task.get("candidate_grid", task.get("candidate_combinations")))
    if candidate_raw is None:
        raise CalibrationError("task requires finite candidate combinations")
    stop_parameterization = str(task.get("stop_parameterization", "weight"))
    global_rules = parse_rules(task.get("rules"))

    train_block = _role_block(task, "training")
    train_catalog = _role_catalog(task, train_block, "training")
    train_records = _role_records(train_block, "training")
    if not train_records and isinstance(task.get("training_records"), Sequence):
        train_records = parse_records(task["training_records"])
    train_rules = merge_rules(global_rules, train_block.get("rules"))

    try:
        fit = fit_calibration(
            train_records, candidate_raw, train_catalog, train_rules,
            stop_parameterization=stop_parameterization,
        )
    except UnestimableCalibrationError as exc:
        if raise_on_unestimable:
            raise
        return {
            "status": "unestimable",
            "reason": str(exc),
            "candidate_losses": [loss.to_dict() for loss in exc.candidate_losses],
        }

    result: dict[str, Any] = fit.to_dict()

    holdout_block = _role_block(task, "holdout")
    holdout_records = _role_records(holdout_block, "holdout") if holdout_block else ()
    if not holdout_records and isinstance(task.get("holdout_records"), Sequence):
        holdout_records = parse_records(task["holdout_records"])
    if holdout_records:
        holdout_catalog = _role_catalog(task, holdout_block, "holdout")
        holdout_rules = merge_rules(global_rules, holdout_block.get("rules"))
        evaluation = fit.score_holdout(holdout_records, holdout_catalog, holdout_rules)
        result["holdout"] = evaluation.to_dict()

    online_block = _role_block(task, "online")
    online_queries = online_block.get("queries") or online_block.get("records") or task.get("online_queries") or task.get("queries")
    if online_queries is not None:
        online_catalog = _role_catalog(task, online_block, "online")
        online_rules = merge_rules(global_rules, online_block.get("rules"))
        query_records = parse_records(online_queries, query=True)
        reports = tuple(
            next_step_probabilities(record, fit.selected, online_catalog, online_rules)
            for record in query_records
        )
        # Query identities are independent; canonical order makes shard/input
        # reordering produce the same published JSON structure.
        reports = tuple(sorted(reports, key=lambda report: report.query_id))
        result["online"] = {
            "queries": [report.to_dict() for report in reports],
            "probabilities": {
                report.query_id: {
                    "status": report.status,
                    "eligible_items": list(report.eligible_items),
                    "item_probabilities": dict(report.probabilities),
                    "active_end_probability": report.stop_probability,
                }
                for report in reports
            },
        }

    result["status"] = "estimated"
    return result
