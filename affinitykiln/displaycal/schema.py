"""Canonical input types and tolerant JSON/dict parsing."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite, log
from typing import Any, Mapping, Sequence

from .errors import DisplayValidationError


ACTIVE_STOP = "active_stop"
PAGE_CAP = "page_cap"

_ACTIVE_ALIASES = {
    "active", "active_stop", "active_end", "active_close", "active termination",
    "user_stop", "user_end", "user_close", "customer_stop", "customer_end",
    "customer_active_end", "manual_stop", "manual_end", "stop", "stopped",
    "closed_by_user", "user_ended", "active_termination", "主动结束", "顾客主动结束",
    "主动关闭", "用户主动结束", "用户结束",
}
_CAP_ALIASES = {
    "page_cap", "page_limit", "page_click_limit", "click_cap", "click_limit",
    "max_clicks", "maximum_clicks", "page_max_clicks", "cap_reached",
    "page_cap_reached", "limit_reached", "click_limit_reached", "page_full",
    "page_limit_reached", "上限", "页面上限", "达到页面上限", "点击上限",
    "达到点击上限", "page click cap",
}


def _number(value: Any, name: str, *, positive: bool = False, non_negative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{name} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite number") from exc
    if not isfinite(result):
        raise ValueError(f"{name} must be finite")
    if positive and result <= 0:
        raise ValueError(f"{name} must be positive")
    if non_negative and result < 0:
        raise ValueError(f"{name} must be non-negative")
    return result


def _identity(value: Any) -> str:
    if value is None:
        raise ValueError("missing identity")
    if isinstance(value, bool):
        raise ValueError("identity must be a string or integer")
    return str(value)


def _mapping(value: Any) -> Mapping[str, Any]:
    if value is None:
        return {}
    if isinstance(value, Mapping):
        return value
    raise ValueError("expected an object")


def _first(mapping: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default


def _id_from_entry(entry: Any) -> str:
    if isinstance(entry, Mapping):
        for key in ("item_id", "id", "item", "key", "product_id", "sku"):
            if key in entry and entry[key] is not None:
                return _identity(entry[key])
        raise ValueError("item entry has no identity")
    return _identity(entry)


def extract_ids(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, (str, int)) and not isinstance(value, bool):
        return (_identity(value),)
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return tuple(_id_from_entry(entry) for entry in value)
    raise ValueError("expected a list of item identities")


def normalize_end_reason(value: Any, display_id: str = "?") -> str:
    if value is None:
        raise DisplayValidationError(display_id, "missing_end_reason", "end reason is missing")
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    # Chinese phrases do not contain the separators above; compare raw too.
    raw = str(value).strip()
    if text in _ACTIVE_ALIASES or raw in _ACTIVE_ALIASES:
        return ACTIVE_STOP
    if text in _CAP_ALIASES or raw in _CAP_ALIASES:
        return PAGE_CAP
    raise DisplayValidationError(
        display_id, "unknown_end_reason", f"unknown end reason {value!r}", end_reason=value
    )


@dataclass(frozen=True)
class Candidate:
    """One caller-provided ``(temperature, stop_weight)`` combination.

    ``stop_weight`` is the direct unnormalized mass of the active-end alternative:
    its softmax logit is ``log(stop_weight)``.  Inputs using an additive stop
    logit are converted by :func:`parse_candidate`.
    """

    temperature: float
    stop_weight: float
    index: int | None = None
    parameterization: str = "weight"
    raw_stop: float | None = None

    def __post_init__(self) -> None:
        _number(self.temperature, "temperature", positive=True)
        _number(self.stop_weight, "stop_weight", non_negative=True)
        if self.parameterization not in ("weight", "logit"):
            raise ValueError("unsupported stop parameterization")

    @property
    def stop_logit(self) -> float:
        # The engine always uses ``stop_weight`` as direct unnormalized mass;
        # its softmax logit is therefore log(stop_weight).  A caller-supplied
        # additive logit is converted to exp(logit) during parsing.
        return log(self.stop_weight) if self.stop_weight > 0.0 else float("-inf")

    def as_tuple(self) -> tuple[float, float]:
        return (self.temperature, self.stop_weight)


def parse_candidate(raw: Any, index: int | None = None, stop_parameterization: str = "weight") -> Candidate:
    if isinstance(raw, Candidate):
        return raw
    if isinstance(raw, Mapping):
        temperature = _first(raw, ("temperature", "temp", "tau", "temperature_scale", "T"))
        stop_raw = _first(raw, ("stop_weight", "end_weight", "active_end_weight", "stop_mass",
                                "end_mass", "stop", "active_stop_weight"))
        stop_logit_raw = _first(raw, ("stop_logit", "stop_bias", "end_logit", "stop_utility",
                                     "end_utility"))
        param = str(_first(raw, ("stop_parameterization", "stop_kind"), stop_parameterization))
        if stop_logit_raw is not None:
            stop_value = _number(stop_logit_raw, "stop_logit")
            param = "logit"
        elif stop_raw is not None:
            stop_value = _number(stop_raw, "stop_weight")
        else:
            raise ValueError("candidate requires a stop weight or stop logit")
        temperature = _number(temperature, "temperature", positive=True)
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        if len(raw) != 2:
            raise ValueError("candidate combination must contain exactly temperature and stop weight")
        temperature = _number(raw[0], "temperature", positive=True)
        stop_value = _number(raw[1], "stop_weight")
        param = stop_parameterization
    else:
        raise ValueError("candidate must be a two-element sequence or an object")

    if param == "logit":
        from math import exp

        canonical = exp(stop_value)
        raw_stop = stop_value
    elif param == "weight":
        canonical = stop_value
        raw_stop = stop_value
    else:
        raise ValueError("stop_parameterization must be 'weight' or 'logit'")
    return Candidate(temperature, canonical, index=index, parameterization=param, raw_stop=raw_stop)


def parse_candidates(raw: Any, stop_parameterization: str = "weight") -> tuple[Candidate, ...]:
    if isinstance(raw, Candidate):
        return (raw,)
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
        raise ValueError("candidate grid must be a finite ordered list")
    candidates = tuple(parse_candidate(item, i, stop_parameterization) for i, item in enumerate(raw))
    if not candidates:
        raise ValueError("candidate grid must not be empty")
    return candidates


@dataclass(frozen=True)
class ScoreCatalog:
    """Frozen item scores and optional group memberships for one catalog version."""

    version: str
    scores: Mapping[str, float]
    declared_shards: tuple[str, ...] = ()
    shard_scores: Mapping[str, Mapping[str, float]] = field(default_factory=dict)
    item_groups: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    role: str = "catalog"

    def __post_init__(self) -> None:
        object.__setattr__(self, "version", _identity(self.version))
        scores = {_identity(k): _number(v, f"score[{k}]") for k, v in _mapping(self.scores).items()}
        object.__setattr__(self, "scores", scores)
        object.__setattr__(self, "declared_shards", tuple(_identity(x) for x in self.declared_shards))
        shards = {
            _identity(sid): {_identity(k): _number(v, f"shard {sid} score[{k}]") for k, v in _mapping(payload).items()}
            for sid, payload in _mapping(self.shard_scores).items()
        }
        object.__setattr__(self, "shard_scores", shards)
        groups = {
            _identity(item): tuple(_identity(g) for g in extract_ids(membership))
            for item, membership in _mapping(self.item_groups).items()
        }
        object.__setattr__(self, "item_groups", groups)

    def has_item(self, item: str) -> bool:
        return _identity(item) in self.scores

    def score(self, item: str) -> float:
        item = _identity(item)
        try:
            return self.scores[item]
        except KeyError as exc:
            raise KeyError(f"item {item!r} is absent from {self.role} catalog {self.version!r}") from exc

    def groups_for(self, item: str) -> tuple[str, ...]:
        return self.item_groups.get(_identity(item), ())

    def missing_shards(self, required: Sequence[str] = ()) -> tuple[str, ...]:
        required_ids = tuple(_identity(x) for x in required) or self.declared_shards
        return tuple(sorted(set(sid for sid in required_ids if sid not in self.shard_scores and sid != "__central__")))

    def ensure_ready(self, required: Sequence[str] = ()) -> None:
        missing = self.missing_shards(required)
        if missing:
            from .errors import CatalogNotReadyError

            raise CatalogNotReadyError(self.version, missing, self.role)


def _catalog_scores_from_item_list(items: Any) -> dict[str, float]:
    scores: dict[str, float] = {}
    for entry in items:
        if isinstance(entry, Mapping):
            item_id = _id_from_entry(entry)
            score = _first(entry, ("score", "recommendation_score", "frozen_score", "calibrated_base_score", "logit", "value"))
            if score is None:
                raise ValueError(f"catalog item {item_id!r} has no score")
            scores[item_id] = _number(score, f"score[{item_id}]")
        else:
            raise ValueError("catalog item entries must be objects")
    return scores


def _scores_from_shard_payload(payload_map: Mapping[str, Any], shard_id: str) -> dict[str, float]:
    score_map = _first(payload_map, ("scores", "item_scores", "recommendation_scores"))
    if isinstance(score_map, Mapping):
        return {_identity(k): _number(v, f"shard {shard_id} score[{k}]") for k, v in score_map.items()}
    items = _first(payload_map, ("items", "catalog_items", "products"), None)
    if isinstance(items, Sequence) and not isinstance(items, (str, bytes, bytearray)):
        return _catalog_scores_from_item_list(items)
    # Tolerate a shard written directly as {item_id: score}.
    if payload_map and all(
        isinstance(value, (int, float)) and not isinstance(value, bool) for value in payload_map.values()
    ):
        return {_identity(k): _number(v, f"shard {shard_id} score[{k}]") for k, v in payload_map.items()}
    return {}


def parse_catalog(raw: Any, role: str = "catalog") -> ScoreCatalog:
    if isinstance(raw, ScoreCatalog):
        return raw
    data = _mapping(raw)
    version = _first(data, ("version", "catalog_version", "catalog_id", "version_id"))
    if version is None:
        raise ValueError(f"{role} catalog requires a version")

    merged_scores: dict[str, float] = {}
    shard_scores: dict[str, dict[str, float]] = {}
    merged_groups: dict[str, tuple[str, ...]] = {}

    top_scores = _first(data, ("scores", "item_scores", "recommendation_scores", "frozen_scores"))
    if isinstance(top_scores, Mapping):
        merged_scores.update({_identity(k): _number(v, f"score[{k}]") for k, v in top_scores.items()})
    elif isinstance(top_scores, Sequence):
        merged_scores.update(_catalog_scores_from_item_list(top_scores))

    top_items = _first(data, ("items", "catalog_items", "products"))
    if isinstance(top_items, Sequence) and not isinstance(top_items, (str, bytes)):
        for item_id, score in _catalog_scores_from_item_list(top_items).items():
            if item_id in merged_scores and merged_scores[item_id] != score:
                raise ValueError(f"conflicting scores for catalog item {item_id!r}")
            merged_scores[item_id] = score
        for entry in top_items:
            if isinstance(entry, Mapping) and entry.get("groups") is not None:
                merged_groups[_id_from_entry(entry)] = tuple(extract_ids(entry["groups"]))

    raw_shards = _first(data, ("shards", "catalog_shards", "shard_data"))
    declared = _first(data, ("declared_shards", "required_shards", "shard_ids", "declared_shard_ids"), ())
    declared_ids = tuple(extract_ids(declared)) if declared is not None else ()

    if isinstance(raw_shards, Mapping):
        for shard_id, payload in raw_shards.items():
            sid = _identity(shard_id)
            payload_map = _mapping(payload)
            part = _scores_from_shard_payload(payload_map, sid)
            shard_scores[sid] = part
            for item_id, score in part.items():
                if item_id in merged_scores and merged_scores[item_id] != score:
                    raise ValueError(f"conflicting score for item {item_id!r} across catalog shards")
                merged_scores[item_id] = score
            shard_groups = _first(payload_map, ("item_groups", "groups", "group_memberships"))
            if isinstance(shard_groups, Mapping):
                for item, groups in shard_groups.items():
                    merged_groups[_identity(item)] = tuple(extract_ids(groups))
            items = _first(payload_map, ("items", "catalog_items", "products"))
            if isinstance(items, Sequence):
                for entry in items:
                    if isinstance(entry, Mapping) and entry.get("groups") is not None:
                        merged_groups[_id_from_entry(entry)] = tuple(extract_ids(entry["groups"]))
    elif isinstance(raw_shards, Sequence) and not isinstance(raw_shards, (str, bytes)):
        for entry in raw_shards:
            entry_map = _mapping(entry)
            sid = _identity(_first(entry_map, ("shard_id", "shard", "id", "name"), f"shard-{len(shard_scores)}"))
            part = _scores_from_shard_payload(entry_map, sid)
            shard_scores[sid] = part
            for item_id, score in part.items():
                if item_id in merged_scores and merged_scores[item_id] != score:
                    raise ValueError(f"conflicting score for item {item_id!r} across catalog shards")
                merged_scores[item_id] = score

    if not shard_scores and merged_scores:
        shard_scores["__central__"] = dict(merged_scores)

    top_groups = _first(data, ("item_groups", "product_groups", "group_memberships", "item_to_groups"))
    if isinstance(top_groups, Mapping):
        for item, groups in top_groups.items():
            merged_groups[_identity(item)] = tuple(extract_ids(groups))

    if not declared_ids and shard_scores:
        declared_ids = tuple(sorted(shard_scores))
    return ScoreCatalog(
        version=_identity(version),
        scores=merged_scores,
        declared_shards=declared_ids,
        shard_scores=shard_scores,
        item_groups=merged_groups,
        role=role,
    )


@dataclass(frozen=True)
class Rules:
    page_cap: int | None = None
    group_limits: Mapping[str, int] = field(default_factory=dict)
    item_groups: Mapping[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.page_cap is not None:
            cap = int(self.page_cap)
            if cap <= 0 or float(cap) != float(self.page_cap):
                raise ValueError("page cap must be a positive integer")
            object.__setattr__(self, "page_cap", cap)
        limits = {
            _identity(group): int(limit)
            for group, limit in _mapping(self.group_limits).items()
        }
        for group, limit in limits.items():
            if limit <= 0:
                raise ValueError(f"group limit for {group!r} must be positive")
        object.__setattr__(self, "group_limits", limits)
        groups = {
            _identity(item): tuple(_identity(g) for g in extract_ids(membership))
            for item, membership in _mapping(self.item_groups).items()
        }
        object.__setattr__(self, "item_groups", groups)

    def with_overrides(self, record: "DisplayRecord") -> "Rules":
        limits = dict(self.group_limits)
        limits.update(record.group_limits)
        groups = dict(self.item_groups)
        groups.update(record.item_groups)
        cap = record.page_cap if record.page_cap is not None else self.page_cap
        return Rules(page_cap=cap, group_limits=limits, item_groups=groups)


def _normalize_group_limits(raw: Any) -> dict[str, int]:
    if raw is None:
        return {}
    data = _mapping(raw)
    normalized: dict[str, int] = {}
    for group, value in data.items():
        if isinstance(value, Mapping):
            value = _first(value, ("limit", "cap", "quota", "max_clicks"))
        if isinstance(value, bool) or not isinstance(value, (int, float, str)):
            raise ValueError(f"group limit for {group!r} must be an integer")
        limit = int(value)
        if float(limit) != float(value) or limit <= 0:
            raise ValueError(f"group limit for {group!r} must be a positive integer")
        normalized[_identity(group)] = limit
    return normalized


def parse_rules(raw: Any = None) -> Rules:
    if raw is None:
        return Rules()
    if isinstance(raw, Rules):
        return raw
    data = _mapping(raw)
    cap = _first(data, ("page_cap", "max_clicks", "page_click_limit", "click_limit",
                        "maximum_clicks", "page_limit", "click_cap"))
    group_limits = _first(data, ("group_limits", "group_caps", "activity_group_limits",
                                 "activity_limits", "group_quota"))
    if group_limits is None and isinstance(_first(data, ("groups", "activity_groups")), Mapping):
        group_limits = _first(data, ("groups", "activity_groups"))
    item_groups = _first(data, ("item_groups", "product_groups", "group_memberships",
                                "item_to_groups", "item_group_membership"))
    return Rules(page_cap=None if cap is None else cap,
                 group_limits=_normalize_group_limits(group_limits),
                 item_groups={} if item_groups is None else item_groups)


@dataclass(frozen=True)
class DisplayRecord:
    display_id: str
    visible_items: tuple[str, ...]
    clicked_items: tuple[str, ...]
    end_reason: str | None
    catalog_version: str | None = None
    declared_shards: tuple[str, ...] = ()
    page_cap: int | None = None
    group_limits: Mapping[str, int] = field(default_factory=dict)
    item_groups: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    click_order: tuple[str, ...] | None = None
    source_index: int | None = None
    query_id: str | None = None
    raw: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "display_id", _identity(self.display_id))
        object.__setattr__(self, "visible_items", tuple(dict.fromkeys(extract_ids(self.visible_items))))
        clicked = tuple(extract_ids(self.clicked_items))
        object.__setattr__(self, "clicked_items", clicked)
        if self.end_reason is not None:
            object.__setattr__(self, "end_reason", normalize_end_reason(self.end_reason, self.display_id))
        if self.catalog_version is not None:
            object.__setattr__(self, "catalog_version", _identity(self.catalog_version))
        object.__setattr__(self, "declared_shards", tuple(extract_ids(self.declared_shards)))
        if self.page_cap is not None:
            cap = int(self.page_cap)
            if cap <= 0:
                raise DisplayValidationError(self.display_id, "invalid_page_cap", "page cap must be positive")
            object.__setattr__(self, "page_cap", cap)
        object.__setattr__(self, "group_limits", dict(_mapping(self.group_limits)))
        object.__setattr__(self, "item_groups", dict(_mapping(self.item_groups)))
        if self.click_order is not None:
            object.__setattr__(self, "click_order", tuple(extract_ids(self.click_order)))


def parse_display(raw: Any, index: int | None = None, *, query: bool = False) -> DisplayRecord:
    if isinstance(raw, DisplayRecord):
        return raw
    data = _mapping(raw)
    did = _first(data, ("display_id", "id", "display", "impression_id", "record_id", "query_id", "request_id"))
    if did is None:
        raise ValueError(f"record at index {index} lacks display/query identity")
    did = _identity(did)
    qid = _first(data, ("query_id", "request_id")) if query else None
    visible = _first(data, ("visible_items", "visible", "shown_items", "exposure_items",
                            "candidate_items", "eligible_items", "items", "catalog_items"), ())
    clicked = _first(data, ("clicked_items", "clicks", "selected_items", "clicked", "final_clicks",
                            "click_set", "selected", "prefix", "click_prefix"), ())
    reason = _first(data, ("end_reason", "closing_reason", "termination_reason", "reason",
                           "end_type", "close_reason", "terminal_reason"))
    catalog_version = _first(data, ("catalog_version", "catalog_id", "version"))
    catalog = _first(data, ("catalog", "catalog_ref"))
    if catalog_version is None and isinstance(catalog, str):
        catalog_version = catalog
    shards = _first(data, ("catalog_shards", "declared_shards", "shard_ids", "shards"))
    if isinstance(shards, Sequence) and not isinstance(shards, (str, bytes, Mapping)):
        declared = tuple(extract_ids(shards))
    else:
        declared = ()
    cap = _first(data, ("page_cap", "max_clicks", "page_click_limit", "click_limit", "page_limit"))
    group_limits = _first(data, ("group_limits", "group_caps", "activity_group_limits", "group_quota"), {})
    item_groups = _first(data, ("item_groups", "product_groups", "group_memberships", "item_to_groups"), {})
    order = _first(data, ("click_order", "ordered_clicks", "sequence", "click_sequence"))
    return DisplayRecord(
        display_id=did,
        visible_items=extract_ids(visible),
        clicked_items=extract_ids(clicked),
        end_reason=None if reason is None else normalize_end_reason(reason, did),
        catalog_version=None if catalog_version is None else _identity(catalog_version),
        declared_shards=declared,
        page_cap=None if cap is None else cap,
        group_limits={} if group_limits is None else group_limits,
        item_groups={} if item_groups is None else item_groups,
        click_order=None if order is None else extract_ids(order),
        source_index=index,
        query_id=None if qid is None else _identity(qid),
        raw=data,
    )


def parse_records(raw: Any, *, query: bool = False) -> tuple[DisplayRecord, ...]:
    if isinstance(raw, DisplayRecord):
        return (raw,)
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray, Mapping)):
        return tuple(parse_display(item, i, query=query) for i, item in enumerate(raw))
    if isinstance(raw, Mapping):
        records = _first(raw, ("displays", "records", "logs", "events", "queries", "items"), None)
        if records is not None:
            return parse_records(records, query=query)
    raise ValueError("expected a list of display records")
