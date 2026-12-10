"""Exact set/end-reason likelihood and online next-step probabilities.

The training log sums over every legal click order implicitly through a subset
DP.  It never materializes permutations.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

from .errors import (
    CalibrationError,
    CatalogNotReadyError,
    DisplayValidationError,
    PrefixValidationError,
)
from .schema import ACTIVE_STOP, PAGE_CAP, Candidate, DisplayRecord, Rules, ScoreCatalog


NEG_INF = float("-inf")


def logaddexp(a: float, b: float) -> float:
    if a == NEG_INF:
        return b
    if b == NEG_INF:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


def logsumexp(values: Sequence[float]) -> float:
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return NEG_INF
    peak = max(finite)
    return peak + math.log(sum(math.exp(v - peak) for v in finite))


def softmax_distribution(logits: Sequence[float]) -> tuple[tuple[float, ...], float]:
    """Return probabilities and log-normalizer for finite/non-finite logits."""
    log_z = logsumexp(logits)
    if log_z == NEG_INF:
        return tuple(0.0 for _ in logits), NEG_INF
    return tuple(math.exp(v - log_z) if math.isfinite(v) else 0.0 for v in logits), log_z


@dataclass(frozen=True)
class PreparedDisplay:
    record: DisplayRecord
    catalog: ScoreCatalog
    rules: Rules
    target: tuple[str, ...]
    group_of: Any


def prepare_display(
    record: DisplayRecord,
    catalog: ScoreCatalog,
    base_rules: Rules | Mapping[str, Any] | None = None,
    *,
    check_terminal: bool = True,
) -> PreparedDisplay:
    """Validate one display and build its immutable scoring view."""
    rules = base_rules if isinstance(base_rules, Rules) else Rules() if base_rules is None else Rules(
        page_cap=base_rules.get("page_cap"),
        group_limits=base_rules.get("group_limits", {}),
        item_groups=base_rules.get("item_groups", {}),
    )
    rules = rules.with_overrides(record)

    if record.catalog_version is not None and record.catalog_version != catalog.version:
        raise CalibrationError(
            f"catalog version mismatch for display {record.display_id!r}: "
            f"record declares {record.catalog_version!r}, catalog is {catalog.version!r}; "
            "training, holdout and online catalogs must not be mixed"
        )
    try:
        catalog.ensure_ready(record.declared_shards)
    except CatalogNotReadyError as exc:
        raise CatalogNotReadyError(
            catalog.version, exc.missing_shards, catalog.role, record.display_id
        ) from exc

    visible = record.visible_items
    clicked = record.clicked_items
    visible_set = set(visible)

    for item in visible:
        if not catalog.has_item(item):
            raise DisplayValidationError(
                record.display_id, "catalog_item_missing",
                f"visible item {item!r} is absent from catalog {catalog.version!r}",
                item=item, catalog_version=catalog.version,
            )
    for item in clicked:
        if not catalog.has_item(item):
            raise DisplayValidationError(
                record.display_id, "selected_item_not_in_catalog",
                f"selected item {item!r} is absent from catalog {catalog.version!r}",
                item=item, catalog_version=catalog.version,
            )
        if item not in visible_set:
            raise DisplayValidationError(
                record.display_id, "selected_item_not_visible",
                f"selected item {item!r} is not in the retained visible set",
                item=item,
            )
    if len(set(clicked)) != len(clicked):
        duplicates = sorted({x for x in clicked if clicked.count(x) > 1})
        raise DisplayValidationError(
            record.display_id, "duplicate_clicked_item",
            f"clicked set contains repeated item(s): {duplicates}", items=duplicates,
        )

    def group_of(item: str) -> tuple[str, ...]:
        if item in rules.item_groups:
            return tuple(rules.item_groups[item])
        return catalog.groups_for(item)

    counts: dict[str, int] = {}
    for item in clicked:
        for group in group_of(item):
            counts[group] = counts.get(group, 0) + 1

    for group, limit in rules.group_limits.items():
        count = counts.get(group, 0)
        if count > limit:
            offending = [item for item in clicked if group in group_of(item)]
            raise DisplayValidationError(
                record.display_id, "group_limit_exceeded",
                f"group {group!r} has {count} clicked products but limit is {limit}",
                group=group, limit=limit, count=count, items=tuple(offending),
            )

    cap = rules.page_cap
    if cap is not None and len(clicked) > cap:
        raise DisplayValidationError(
            record.display_id, "page_cap_exceeded",
            f"display has {len(clicked)} clicks but page click cap is {cap}",
            page_cap=cap, click_count=len(clicked),
        )

    if check_terminal and record.end_reason == PAGE_CAP:
        if cap is None or len(clicked) != cap:
            raise DisplayValidationError(
                record.display_id, "terminal_reason_count_mismatch",
                "page-cap termination requires exactly the page cap number of clicks",
                page_cap=cap, click_count=len(clicked),
            )
    if check_terminal and record.end_reason is None:
        raise DisplayValidationError(record.display_id, "missing_end_reason", "display has no end reason")

    target = tuple(sorted(set(clicked)))
    return PreparedDisplay(record, catalog, rules, target, group_of)


def group_counts(clicked: Sequence[str], group_of) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in clicked:
        for group in group_of(item):
            counts[group] = counts.get(group, 0) + 1
    return counts


def eligible_items(
    visible: Sequence[str],
    clicked: Sequence[str] | set[str],
    rules: Rules,
    group_of,
) -> tuple[str, ...]:
    clicked_set = set(clicked)
    counts = group_counts(clicked_set, group_of)
    result: list[str] = []
    for item in visible:
        if item in clicked_set:
            continue
        blocked = False
        for group in group_of(item):
            limit = rules.group_limits.get(group)
            if limit is not None and counts.get(group, 0) >= limit:
                blocked = True
                break
        if not blocked:
            result.append(item)
    return tuple(result)


def _state_log_normalizer(
    prepared: PreparedDisplay,
    clicked: Sequence[str],
    candidate: Candidate,
    *,
    include_stop: bool = True,
) -> float:
    eligible = eligible_items(prepared.record.visible_items, clicked, prepared.rules, prepared.group_of)
    logits = [prepared.catalog.score(item) / candidate.temperature for item in eligible]
    if include_stop and candidate.stop_weight > 0.0:
        logits.append(math.log(candidate.stop_weight))
    return logsumexp(logits)


def click_set_log_probability(prepared: PreparedDisplay, candidate: Candidate) -> float:
    """Sum probability of all legal orders of the observed clicked set."""
    target = prepared.target
    k = len(target)
    if k == 0:
        return 0.0
    size = 1 << k
    dp = [NEG_INF] * size
    dp[0] = 0.0
    log_z_cache: dict[int, float] = {}

    for mask in range(size):
        current = dp[mask]
        if current == NEG_INF:
            continue
        if mask == size - 1:
            continue
        if mask not in log_z_cache:
            clicked = tuple(target[j] for j in range(k) if mask & (1 << j))
            log_z_cache[mask] = _state_log_normalizer(prepared, clicked, candidate)
        log_z = log_z_cache[mask]
        for j, item in enumerate(target):
            bit = 1 << j
            if mask & bit:
                continue
            log_choice = prepared.catalog.score(item) / candidate.temperature - log_z
            next_mask = mask | bit
            dp[next_mask] = logaddexp(dp[next_mask], current + log_choice)
    return dp[size - 1]


@dataclass(frozen=True)
class DisplayScore:
    display_id: str
    log_probability: float
    event_quality: float = 1.0
    end_reason: str | None = None
    click_count: int = 0
    status: str = "scored"
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "display_id": self.display_id,
            "log_probability": self.log_probability,
            "probability": math.exp(self.log_probability) if math.isfinite(self.log_probability) else 0.0,
            "event_quality": self.event_quality,
            "end_reason": self.end_reason,
            "click_count": self.click_count,
            "status": self.status,
            **dict(self.details),
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)


def display_log_probability(
    record: DisplayRecord,
    candidate: Candidate,
    catalog: ScoreCatalog,
    rules: Rules | Mapping[str, Any] | None = None,
) -> DisplayScore:
    """Compute the joint log probability of clicked set and closing reason."""
    prepared = prepare_display(record, catalog, rules)
    cap = prepared.rules.page_cap
    k = len(prepared.target)

    # Explicit hard-quality rule: an active stop cannot coexist with a full page.
    if record.end_reason == ACTIVE_STOP and cap is not None and k == cap:
        return DisplayScore(
            record.display_id, NEG_INF, 0.0, ACTIVE_STOP, k,
            status="impossible_active_stop_at_page_cap",
            details={"page_cap": cap},
        )

    click_logp = click_set_log_probability(prepared, candidate)
    if record.end_reason == PAGE_CAP:
        return DisplayScore(
            record.display_id, click_logp, 1.0, PAGE_CAP, k,
            status="scored_page_cap",
        )

    # Active stop after the final clicked set.
    final_eligible = eligible_items(
        prepared.record.visible_items, prepared.target, prepared.rules, prepared.group_of
    )
    if not final_eligible:
        stop_logp = 0.0  # forced active end: probability one
    elif candidate.stop_weight <= 0.0:
        stop_logp = NEG_INF
    else:
        log_z = _state_log_normalizer(prepared, prepared.target, candidate, include_stop=True)
        stop_logp = math.log(candidate.stop_weight) - log_z
    return DisplayScore(
        record.display_id, click_logp + stop_logp, 1.0, ACTIVE_STOP, k,
        status="scored_active_stop",
        details={"final_eligible_items": final_eligible, "stop_log_probability": stop_logp},
    )


@dataclass(frozen=True)
class NextStepReport:
    query_id: str
    status: str
    ok: bool
    probabilities: Mapping[str, float]
    stop_probability: float | None
    eligible_items: tuple[str, ...] = ()
    display_id: str | None = None
    catalog_version: str | None = None
    message: str | None = None
    details: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "display_id": self.display_id,
            "status": self.status,
            "ok": self.ok,
            "catalog_version": self.catalog_version,
            "eligible_items": list(self.eligible_items),
            "probabilities": dict(self.probabilities),
            "active_end_probability": self.stop_probability,
            "message": self.message,
            **dict(self.details),
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.to_dict().get(key, default)


READY = "ready"
PAGE_CAP_REACHED = "page_cap_reached"
INVALID_PREFIX = "invalid_prefix"
CATALOG_INCOMPLETE = "catalog_incomplete"
NO_ELIGIBLE = "no_eligible_items"


def next_step_probabilities(
    query: DisplayRecord,
    candidate: Candidate,
    catalog: ScoreCatalog,
    rules: Rules | Mapping[str, Any] | None = None,
) -> NextStepReport:
    """Return next-step probabilities for a legal ongoing ordered prefix."""
    qid = query.query_id or query.display_id
    try:
        if query.catalog_version is not None and query.catalog_version != catalog.version:
            raise CalibrationError("catalog version mismatch for online query")
        catalog.ensure_ready(query.declared_shards)
        base_rules = rules if isinstance(rules, Rules) else Rules() if rules is None else Rules(
            page_cap=rules.get("page_cap"), group_limits=rules.get("group_limits", {}),
            item_groups=rules.get("item_groups", {}),
        )
        effective_rules = base_rules.with_overrides(query)
        prefix = query.clicked_items
        cap = effective_rules.page_cap

        if cap is not None and len(prefix) > cap:
            raise PrefixValidationError(
                qid, INVALID_PREFIX, f"prefix has {len(prefix)} clicks but page cap is {cap}",
                reason_code="page_cap_exceeded", page_cap=cap, prefix_length=len(prefix),
            )

        visible_set = set(query.visible_items)
        for item in query.visible_items:
            if not catalog.has_item(item):
                raise DisplayValidationError(query.display_id, "catalog_item_missing", f"missing visible item {item}", item=item)

        def group_of(local_item: str) -> tuple[str, ...]:
            if local_item in effective_rules.item_groups:
                return tuple(effective_rules.item_groups[local_item])
            return catalog.groups_for(local_item)

        seen: set[str] = set()
        for t, item in enumerate(prefix):
            if item in seen:
                raise PrefixValidationError(qid, INVALID_PREFIX, f"duplicate click {item!r} at position {t}",
                                            reason_code="duplicate_click", item=item, position=t)
            if not catalog.has_item(item):
                raise PrefixValidationError(qid, INVALID_PREFIX, f"clicked item {item!r} is not in catalog",
                                            reason_code="selected_item_not_in_catalog", item=item, position=t)
            if item not in visible_set:
                raise PrefixValidationError(qid, INVALID_PREFIX, f"clicked item {item!r} is not visible",
                                            reason_code="selected_item_not_visible", item=item, position=t)

            current_eligible = eligible_items(query.visible_items, prefix[:t], effective_rules, group_of)
            if item not in current_eligible:
                counts = group_counts(prefix[:t], group_of)
                blocked_groups = [
                    g for g in group_of(item)
                    if effective_rules.group_limits.get(g) is not None
                    and counts.get(g, 0) >= effective_rules.group_limits[g]
                ]
                raise PrefixValidationError(
                    qid, INVALID_PREFIX,
                    f"click {item!r} at position {t} is not eligible",
                    reason_code="item_blocked" if blocked_groups else "item_exited",
                    item=item, position=t, blocked_groups=tuple(blocked_groups),
                )
            seen.add(item)

        if cap is not None and len(prefix) == cap:
            return NextStepReport(
                qid, PAGE_CAP_REACHED, False, {}, None, (), query.display_id, catalog.version,
                "page click cap reached; termination is immediate and no stop alternative is offered",
                {"page_cap": cap, "prefix_length": len(prefix), "validated_prefix": list(prefix)},
            )

        eligible = eligible_items(query.visible_items, prefix, effective_rules, group_of)
        if not eligible:
            return NextStepReport(
                qid, NO_ELIGIBLE, True, {}, 1.0, (), query.display_id, catalog.version,
                "no qualified product remains; active end has probability one",
                {"forced_active_end": True, "prefix_length": len(prefix)},
            )

        item_logits = [catalog.score(item) / candidate.temperature for item in eligible]
        if candidate.stop_weight > 0.0:
            all_logits = item_logits + [math.log(candidate.stop_weight)]
            probs, log_z = softmax_distribution(all_logits)
            item_probs = dict(zip(eligible, probs[: len(eligible)]))
            stop_prob = probs[-1]
            stop_logp = math.log(candidate.stop_weight) - log_z
        else:
            probs, log_z = softmax_distribution(item_logits)
            item_probs = dict(zip(eligible, probs))
            stop_prob = 0.0
            stop_logp = NEG_INF
        return NextStepReport(
            qid, READY, True, item_probs, stop_prob, eligible, query.display_id, catalog.version,
            None,
            {"temperature": candidate.temperature, "stop_weight": candidate.stop_weight,
             "stop_log_probability": stop_logp, "log_normalizer": log_z},
        )
    except CatalogNotReadyError as exc:
        return NextStepReport(qid, CATALOG_INCOMPLETE, False, {}, None, (), query.display_id,
                             query.catalog_version, str(exc), {"missing_shards": exc.missing_shards})
    except (DisplayValidationError, PrefixValidationError, CalibrationError) as exc:
        status = getattr(exc, "status", INVALID_PREFIX)
        details = getattr(exc, "details", {}) or {}
        reason = getattr(exc, "reason", None) or getattr(exc, "reason_code", None)
        if isinstance(exc, PrefixValidationError):
            status = exc.status
            details.update(exc.details)
        elif isinstance(exc, DisplayValidationError):
            status = INVALID_PREFIX
            details.update({"display_id": exc.display_id, "validation_reason": exc.reason})
        else:
            status = INVALID_PREFIX
        return NextStepReport(qid, status, False, {}, None, (), query.display_id,
                              query.catalog_version, str(exc), {"reason_code": reason, **details})
