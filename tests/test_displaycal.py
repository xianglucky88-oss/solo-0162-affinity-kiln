"""Independent checks for display calibration math and batch invariants."""

from __future__ import annotations

import itertools
import json
import math
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from affinitykiln.displaycal import (  # noqa: E402
    ACTIVE_STOP,
    PAGE_CAP,
    CalibrationError,
    CatalogNotReadyError,
    DisplayValidationError,
    Rules,
    ScoreCatalog,
    UnestimableCalibrationError,
    assemble_logical_batch,
    display_log_probability,
    fit_calibration,
    next_step_probabilities,
    parse_candidate,
    parse_catalog,
    parse_display,
    run_calibration_task,
)
from affinitykiln.displaycal.cli import main as cli_main  # noqa: E402


def plain_logsumexp(values):
    if not values:
        return float("-inf")
    peak = max(values)
    return peak + math.log(sum(math.exp(v - peak) for v in values))


def brute_log_probability(record, candidate, catalog: ScoreCatalog, rules: Rules):
    visible = list(record["visible_items"])
    clicked = list(record["clicked_items"])
    reason = record["end_reason"]
    cap = record.get("page_cap", rules.page_cap)
    limits = dict(rules.group_limits)
    groups_map = dict(catalog.item_groups)
    groups_map.update(record.get("item_groups", {}))
    limits.update(record.get("group_limits", {}))

    def groups_of(item):
        return tuple(groups_map.get(item, catalog.groups_for(item)))

    def eligible(prefix):
        clicked_set = set(prefix)
        counts = {}
        for item in prefix:
            for group in groups_of(item):
                counts[group] = counts.get(group, 0) + 1
        out = []
        for item in visible:
            if item in clicked_set:
                continue
            if any(limits.get(g, 0) and counts.get(g, 0) >= limits[g] for g in groups_of(item)):
                continue
            out.append(item)
        return out

    if reason == ACTIVE_STOP and cap is not None and len(clicked) == cap:
        return float("-inf")
    if reason == PAGE_CAP and (cap is None or len(clicked) != cap):
        raise AssertionError("invalid brute terminal case")

    total = 0.0
    temperature, stop_weight = candidate.temperature, candidate.stop_weight
    for order in itertools.permutations(clicked):
        path_probability = 1.0
        prefix = []
        for item in order:
            state_eligible = eligible(prefix)
            logits = [catalog.score(x) / temperature for x in state_eligible]
            if stop_weight > 0:
                logits.append(math.log(stop_weight))
            log_z = plain_logsumexp(logits)
            path_probability *= math.exp(catalog.score(item) / temperature - log_z)
            prefix.append(item)
        if reason == ACTIVE_STOP:
            final_eligible = eligible(clicked)
            if not final_eligible:
                stop_probability = 1.0
            elif stop_weight <= 0:
                stop_probability = 0.0
            else:
                logits = [catalog.score(x) / temperature for x in final_eligible]
                logits.append(math.log(stop_weight))
                log_z = plain_logsumexp(logits)
                stop_probability = stop_weight * math.exp(-log_z)
            path_probability *= stop_probability
        total += path_probability
    return math.log(total) if total > 0 else float("-inf")


class MathTests(unittest.TestCase):
    def setUp(self):
        self.catalog = ScoreCatalog(
            "cat-v1",
            {"a": 2.0, "b": 0.0, "c": -1.0, "d": 1.5},
            item_groups={"a": ("g1",), "c": ("g1",), "d": ("g2",)},
        )
        self.rules = Rules(page_cap=3, group_limits={"g1": 1, "g2": 1})
        self.candidates = [
            parse_candidate((0.7, 0.5), 0),
            parse_candidate((1.0, 1.0), 1),
            parse_candidate((1.5, 2.0), 2),
        ]
        self.records = [
            {
                "display_id": "d1", "catalog_version": "cat-v1",
                "visible_items": ["a", "b"], "clicked_items": ["a"],
                "end_reason": ACTIVE_STOP, "page_cap": 5,
            },
            {
                "display_id": "d2", "catalog_version": "cat-v1",
                "visible_items": ["a", "b"], "clicked_items": ["a", "b"],
                "end_reason": ACTIVE_STOP, "page_cap": 5,
            },
            {
                "display_id": "d3", "catalog_version": "cat-v1",
                "visible_items": ["a", "b"], "clicked_items": ["a", "b"],
                "end_reason": PAGE_CAP, "page_cap": 2,
            },
            {
                "display_id": "d4", "catalog_version": "cat-v1",
                "visible_items": ["a", "b", "c"], "clicked_items": ["a", "b"],
                "end_reason": ACTIVE_STOP,
            },
            {
                "display_id": "d5", "catalog_version": "cat-v1",
                "visible_items": ["a", "c", "d", "b"], "clicked_items": ["d", "a"],
                "end_reason": PAGE_CAP, "page_cap": 2,
            },
            {
                "display_id": "d6", "catalog_version": "cat-v1",
                "visible_items": ["a", "b", "c", "d"], "clicked_items": ["a", "d"],
                "end_reason": ACTIVE_STOP,
            },
        ]

    def test_subset_dp_matches_permutation_enumeration(self):
        for raw in self.records:
            record = parse_display(raw)
            for candidate in self.candidates:
                with self.subTest(display=raw["display_id"], candidate=candidate.index):
                    got = display_log_probability(record, candidate, self.catalog, self.rules).log_probability
                    expected = brute_log_probability(raw, candidate, self.catalog, self.rules)
                    if math.isinf(expected):
                        self.assertEqual(got, expected)
                    else:
                        self.assertLess(abs(got - expected), 1e-12, (got, expected))

    def test_active_stop_at_page_cap_is_minus_infinity_quality_zero(self):
        raw = {
            "display_id": "bad-cap-active", "catalog_version": "cat-v1",
            "visible_items": ["a", "b"], "clicked_items": ["a", "b"],
            "end_reason": ACTIVE_STOP, "page_cap": 2,
        }
        score = display_log_probability(parse_display(raw), self.candidates[1], self.catalog, self.rules)
        self.assertEqual(score.log_probability, float("-inf"))
        self.assertEqual(score.event_quality, 0.0)

    def test_forced_stop_when_no_eligible_item(self):
        query = parse_display({
            "query_id": "q-empty", "visible_items": ["a", "b"], "clicked_items": ["a", "b"],
        }, query=True)
        report = next_step_probabilities(query, self.candidates[1], self.catalog, Rules(page_cap=5))
        self.assertEqual(report.status, "no_eligible_items")
        self.assertEqual(report.eligible_items, ())
        self.assertEqual(report.probabilities, {})
        self.assertEqual(report.stop_probability, 1.0)

    def test_next_step_probabilities_sum_to_one(self):
        query = parse_display({
            "query_id": "q-next", "visible_items": ["a", "b", "c", "d"], "clicked_items": ["a"],
        }, query=True)
        for candidate in self.candidates:
            report = next_step_probabilities(query, candidate, self.catalog, self.rules)
            self.assertEqual(report.status, "ready")
            total = sum(report.probabilities.values()) + report.stop_probability
            self.assertLess(abs(total - 1.0), 1e-12)
            # Clicking a occupies g1; g1's limit blocks c (also in g1).
            self.assertEqual(set(report.probabilities), {"b", "d"})

    def test_prefix_cap_and_illegal_prefix_statuses(self):
        cap_query = parse_display({
            "query_id": "q-cap", "visible_items": ["a", "b"], "clicked_items": ["a", "b"],
        }, query=True)
        report = next_step_probabilities(cap_query, self.candidates[1], self.catalog, Rules(page_cap=2))
        self.assertEqual(report.status, "page_cap_reached")
        self.assertFalse(report.ok)

        duplicate = parse_display({
            "query_id": "q-dup", "visible_items": ["a", "b"], "clicked_items": ["a", "a"],
        }, query=True)
        report = next_step_probabilities(duplicate, self.candidates[1], self.catalog, self.rules)
        self.assertEqual(report.status, "invalid_prefix")
        self.assertIn("duplicate", report.message)

        unknown = parse_display({
            "query_id": "q-unknown", "visible_items": ["a"], "clicked_items": ["zzz"],
        }, query=True)
        report = next_step_probabilities(unknown, self.candidates[1], self.catalog, self.rules)
        self.assertEqual(report.status, "invalid_prefix")
        self.assertEqual(report.details["reason_code"], "selected_item_not_in_catalog")

        blocked = parse_display({
            "query_id": "q-blocked", "visible_items": ["a", "b", "c", "d"],
            "clicked_items": ["a", "c"],
        }, query=True)
        report = next_step_probabilities(blocked, self.candidates[1], self.catalog, self.rules)
        self.assertEqual(report.status, "invalid_prefix")
        self.assertEqual(report.details["reason_code"], "item_blocked")
        self.assertEqual(report.details["blocked_groups"], ("g1",))

        bad_cap = parse_display({
            "query_id": "q-bad-cap", "visible_items": ["a", "b"], "clicked_items": ["a", "zzz"],
        }, query=True)
        report = next_step_probabilities(bad_cap, self.candidates[1], self.catalog, Rules(page_cap=2))
        self.assertEqual(report.status, "invalid_prefix")


class BatchAndContractTests(unittest.TestCase):
    def setUp(self):
        self.train_catalog = parse_catalog({
            "version": "train-cat",
            "declared_shards": ["train-shard-0", "train-shard-1"],
            "shards": {
                "train-shard-0": {"scores": {"a": 2.0, "b": 0.0}},
                "train-shard-1": {"scores": {"c": -1.0, "d": 1.5},
                                  "item_groups": {"a": ["g1"], "c": ["g1"]}},
            },
        }, role="training")
        self.holdout_catalog = parse_catalog({
            "version": "holdout-cat", "scores": {"a": 2.0, "b": 0.0, "c": -1.0, "d": 1.5},
        }, role="holdout")
        self.online_catalog = parse_catalog({
            "version": "online-cat", "scores": {"a": 2.0, "b": 0.0, "c": -1.0, "d": 1.5},
        }, role="online")
        self.rules = {"page_cap": 3, "group_limits": {"g1": 1},
                      "item_groups": {"d": ["g2"]}, "group_limits2": {}}
        # The duplicate key above is invalid Python dict literal? It is a dict with two
        # different keys; remove accidental key by reconstructing below.
        self.rules = {"page_cap": 3, "group_limits": {"g1": 1, "g2": 1},
                      "item_groups": {"d": ["g2"]}}
        self.records = [
            {"display_id": "t1", "catalog_version": "train-cat",
             "visible_items": ["a", "b"], "clicked_items": ["a"], "end_reason": "active_stop"},
            {"display_id": "t2", "catalog_version": "train-cat",
             "visible_items": ["a", "b", "c"], "clicked_items": ["a", "b"], "end_reason": "active_stop"},
            {"display_id": "t3", "catalog_version": "train-cat",
             "visible_items": ["a", "c", "d"], "clicked_items": ["d", "a"], "end_reason": "page_cap",
             "page_cap": 2},
            {"display_id": "t4", "catalog_version": "train-cat",
             "visible_items": ["b", "c", "d"], "clicked_items": ["b", "d"], "end_reason": "active_stop"},
        ]
        self.holdout = [
            {"display_id": "h1", "catalog_version": "holdout-cat",
             "visible_items": ["a", "b"], "clicked_items": ["b"], "end_reason": "active_stop"},
            {"display_id": "h2", "catalog_version": "holdout-cat",
             "visible_items": ["a", "c"], "clicked_items": ["a", "c"], "end_reason": "page_cap",
             "page_cap": 2},
        ]
        self.queries = [
            {"query_id": "o1", "catalog_version": "online-cat",
             "visible_items": ["a", "b", "c", "d"], "clicked_items": ["a"]},
            {"query_id": "o2", "catalog_version": "online-cat",
             "visible_items": ["a", "c"], "clicked_items": ["a", "c"]},
        ]
        self.candidates = [(0.7, 0.5), (1.0, 1.0), (1.5, 2.0), (0.4, 3.0)]

    def test_shard_and_order_invariance(self):
        fit_central = fit_calibration(self.records, self.candidates, self.train_catalog, self.rules)
        reversed_records = list(reversed(self.records))
        fit_reversed = fit_calibration(reversed_records, self.candidates, self.train_catalog, self.rules)
        sharded = {
            "declared_shards": ["s0", "s1"],
            "shards": [
                {"shard_id": "s0", "records": self.records[:2]},
                {"shard_id": "s1", "records": list(reversed(self.records[2:]))},
            ],
        }
        fit_sharded = fit_calibration(sharded, self.candidates, self.train_catalog, self.rules)

        self.assertEqual(fit_central.selected_index, fit_reversed.selected_index)
        self.assertEqual(fit_central.selected_index, fit_sharded.selected_index)
        self.assertEqual(fit_central.selected, fit_sharded.selected)
        self.assertLess(abs(fit_central.training_nll - fit_sharded.training_nll), 1e-12)
        for a, b in zip(fit_central.candidate_losses, fit_sharded.candidate_losses):
            self.assertLess(abs(a.nll - b.nll), 1e-12)

        h_central = fit_central.score_holdout(self.holdout, self.holdout_catalog, self.rules)
        h_sharded = fit_sharded.score_holdout(list(reversed(self.holdout)), self.holdout_catalog, self.rules)
        for did, value in h_central.log_probabilities.items():
            self.assertLess(abs(value - h_sharded.log_probabilities[did]), 1e-12)

        q_central = fit_central.next_steps(self.queries, self.online_catalog, self.rules)
        q_sharded = fit_sharded.next_steps(list(reversed(self.queries)), self.online_catalog, self.rules)
        central_by_id = {r.query_id: r for r in q_central}
        sharded_by_id = {r.query_id: r for r in q_sharded}
        for qid, report in central_by_id.items():
            other = sharded_by_id[qid]
            self.assertEqual(report.status, other.status)
            self.assertLess(abs(report.stop_probability - other.stop_probability), 1e-12)
            for item, prob in report.probabilities.items():
                self.assertLess(abs(prob - other.probabilities[item]), 1e-12)

    def test_tie_picks_earliest_candidate(self):
        candidates = [(1.0, 1.0), (1.0, 1.0)]
        fit = fit_calibration(self.records[:1], candidates, self.train_catalog, self.rules)
        self.assertEqual(fit.selected_index, 0)
        self.assertEqual(fit.selected.temperature, 1.0)
        self.assertEqual(fit.selected.stop_weight, 1.0)
        self.assertEqual(fit.candidate_losses[0].nll, fit.candidate_losses[1].nll)

    def test_no_finite_candidate_is_unestimable(self):
        impossible = [{
            "display_id": "z1", "catalog_version": "train-cat",
            "visible_items": ["a", "b"], "clicked_items": ["a", "b"],
            "end_reason": ACTIVE_STOP, "page_cap": 2,
        }]
        with self.assertRaises(UnestimableCalibrationError):
            fit_calibration(impossible, self.candidates, self.train_catalog, self.rules)

    def test_invalid_selected_item_names_display(self):
        bad = [{
            "display_id": "identify-me-42", "catalog_version": "train-cat",
            "visible_items": ["a"], "clicked_items": ["missing"], "end_reason": ACTIVE_STOP,
        }]
        with self.assertRaises(DisplayValidationError) as context:
            fit_calibration(bad, self.candidates, self.train_catalog, self.rules)
        self.assertEqual(context.exception.display_id, "identify-me-42")
        self.assertEqual(context.exception.reason, "selected_item_not_in_catalog")

    def test_group_quota_violation_names_display(self):
        bad = [{
            "display_id": "group-bad", "catalog_version": "train-cat",
            "visible_items": ["a", "c"], "clicked_items": ["a", "c"],
            "end_reason": ACTIVE_STOP,
        }]
        # g1 has limit one and both a and c occupy it.
        with self.assertRaises(DisplayValidationError) as context:
            fit_calibration(bad, self.candidates, self.train_catalog, self.rules)
        self.assertEqual(context.exception.display_id, "group-bad")
        self.assertEqual(context.exception.reason, "group_limit_exceeded")

    def test_incomplete_catalog_shards_and_role_mixing(self):
        incomplete = parse_catalog({
            "version": "train-cat",
            "declared_shards": ["s0", "s1"],
            "shards": {"s0": {"scores": {"a": 1.0}}},
        })
        record = parse_display(self.records[0])
        with self.assertRaises(CatalogNotReadyError) as context:
            display_log_probability(record, parse_candidate((1, 1)), incomplete, self.rules)
        self.assertEqual(context.exception.display_id, "t1")

        wrong_role = parse_catalog({"version": "different-role", "scores": {"a": 1}})
        with self.assertRaises(CalibrationError):
            display_log_probability(record, parse_candidate((1, 1)), wrong_role, self.rules)

    def test_end_to_end_json_task_and_cli(self):
        task = {
            "candidates": self.candidates,
            "stop_parameterization": "weight",
            "rules": self.rules,
            "training": {"catalog": self.train_catalog.to_dict() if hasattr(self.train_catalog, "to_dict") else {
                "version": "train-cat",
                "declared_shards": ["train-shard-0", "train-shard-1"],
                "shards": {
                    "train-shard-0": {"scores": {"a": 2.0, "b": 0.0}},
                    "train-shard-1": {"scores": {"c": -1.0, "d": 1.5},
                                      "item_groups": {"a": ["g1"], "c": ["g1"]}},
                },
            }, "records": self.records},
            "holdout": {"catalog": {"version": "holdout-cat", "scores": {"a": 2.0, "b": 0.0, "c": -1.0, "d": 1.5}},
                        "records": self.holdout},
            "online": {"catalog": {"version": "online-cat", "scores": {"a": 2.0, "b": 0.0, "c": -1.0, "d": 1.5}},
                       "queries": self.queries},
        }
        result = run_calibration_task(task)
        self.assertEqual(result["status"], "estimated")
        self.assertIn("h1", result["holdout"]["log_probabilities"])
        self.assertIn("o1", result["online"]["probabilities"])
        self.assertTrue(all(math.isfinite(v) for v in result["holdout"]["log_probabilities"].values()))

        with tempfile.TemporaryDirectory() as directory:
            input_path = os.path.join(directory, "task.json")
            output_path = os.path.join(directory, "result.json")
            with open(input_path, "w", encoding="utf-8") as handle:
                json.dump(task, handle)
            code = cli_main(["--input", input_path, "--output", output_path])
            self.assertEqual(code, 0)
            with open(output_path, "r", encoding="utf-8") as handle:
                cli_result = json.load(handle)
            self.assertEqual(cli_result["selected_index"], result["selected_index"])
            self.assertEqual(cli_result["holdout"]["log_probabilities"],
                             result["holdout"]["log_probabilities"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
