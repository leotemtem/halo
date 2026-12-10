"""CPU tests of the triage benchmark: the runbook, the replay tools, the grader and the review-queue metric.

python3 projects/triage_rl_qwen35/test_triage.py -v
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
import sys
import unittest
from datetime import timedelta
from itertools import combinations
from pathlib import Path
from unittest.mock import Mock, patch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import build_triage_data  # noqa: E402
from audit_triage import gate_rl_train_pool, run_audit  # noqa: E402
from build_triage_data import (  # noqa: E402
    POOL_DATASET,
    RL_TRAIN_ROWS_DIGEST,
    SANITY_BLOCKS,
    STAGE_TWO_DRAWS,
    block_dataset_name,
    build_continuation_sft_rows,
    build_env_row,
    build_fresh_eval_rows,
    build_recovery_sft_rows,
    build_sft_row,
    rows_digest,
    verify_pool_dataset,
)
from eval_triage import _run_model_seed, parse_qwen_tool_calls  # noqa: E402
from grader import (  # noqa: E402
    TriageGrade,
    extract_last_json_object,
    grade_triage_episode,
    paired_group_sign_flip,
    reward_group_report,
    risk_ranked_recall,
    rollout_objective,
    select_review_queue,
    summarize_triage_grades,
    verified_incident_recall_at_budget,
)
from investigation import (  # noqa: E402
    misleading_orderings,
    recovery_orderings,
    replay,
    shortest_deciding_path,
    snapshot_of,
)
from report_split import (  # noqa: E402
    compare_pair,
    exact_group_sign_flip,
    group_bootstrap_interval,
    summarize_model,
)
from runbook import (  # noqa: E402
    ESTABLISHED_PRIOR_DAYS,
    INDICATOR,
    LEGITIMATE,
    NEUTRAL,
    PUSH_DENIAL_COUNT,
    SOURCES,
    UNRESOLVED,
    Assessment,
    assess_source,
    decide,
    parse_utc,
)
from scenarios import MECHANISMS, generate_all_cases, generate_rl_train_cases, masked_signature  # noqa: E402
from tools import DEFAULT_MAX_CALLS, ReplaySession  # noqa: E402

CASES = generate_all_cases()
ALL_CASES = [case for split in CASES.values() for case in split]


def _case(variant: str, *, chained: bool | None = None, split: str = "train") -> dict:
    return next(
        c
        for c in CASES[split]
        if c["variant"] == variant
        and (chained is None or c["chained_device_lookup"] == chained)
        and c["note_kind"] == "neutral"
    )


def _investigate(case: dict, max_calls: int = DEFAULT_MAX_CALLS) -> ReplaySession:
    session = ReplaySession(snapshot_of(case), max_calls=max_calls)
    for tool, arguments in case["reference"]["recommended_tools"]:
        session.call_tool(tool, arguments)
    return session


def _reply(case: dict, evidence_ids: list[str], disposition: str | None = None, risk_score: int | None = None) -> str:
    reference = case["reference"]
    return json.dumps(
        {
            "disposition": disposition or reference["disposition"],
            "risk_score": reference["risk_score"] if risk_score is None else risk_score,
            "evidence_ids": evidence_ids,
            "rationale": reference["gold_rationale"],
        }
    )


def _grade(case: dict, reply: str, session: ReplaySession, **extra) -> TriageGrade:
    return grade_triage_episode(
        case_id=case["id"],
        scenario_family=case["scenario_family"],
        reference=case["reference"],
        final_response=reply,
        retrieved_evidence_ids=session.retrieved_evidence_ids,
        tool_calls=len(session.call_history),
        duplicate_calls=session.duplicate_calls,
        invalid_calls=session.invalid_calls,
        **extra,
    )


def _cited(case: dict, session: ReplaySession) -> list[str]:
    return next(s for s in case["reference"]["sufficient_evidence_sets"] if set(s) <= session.retrieved_evidence_ids)


def _synthetic(case_id: str, expected: str, predicted: str | None, risk: int | None, passed: bool) -> TriageGrade:
    return TriageGrade(
        case_id=case_id,
        scenario_family="synthetic",
        expected_disposition=expected,
        pred_disposition=predicted,
        risk_score=risk,
        json_valid=predicted is not None,
        disposition_correct=predicted == expected,
        citation_valid=passed,
        invented_citations=0,
        sufficient_evidence=passed,
        false_dismissal=expected == "escalate" and predicted == "dismiss",
        false_escalation=expected == "dismiss" and predicted == "escalate",
        counts_as_workload=predicted in ("escalate", "request_analyst_review"),
        tool_calls=2,
        duplicate_calls=0,
        objective=float(passed),
        shaping=0.0,
        total_reward=float(passed),
        passed=passed,
    )


class TestRunbook(unittest.TestCase):
    def test_two_independent_readings_decide(self) -> None:
        def reading(*tags: str) -> dict[str, Assessment]:
            return {SOURCES[i]: Assessment(tag) for i, tag in enumerate(tags)}

        self.assertEqual(decide(reading(INDICATOR, INDICATOR)), "escalate")
        self.assertEqual(decide(reading(LEGITIMATE, LEGITIMATE, UNRESOLVED)), "dismiss")
        self.assertEqual(decide(reading(INDICATOR, LEGITIMATE)), "request_analyst_review")
        self.assertEqual(decide(reading(UNRESOLVED, UNRESOLVED, INDICATOR)), "request_analyst_review")
        self.assertIsNone(decide(reading(INDICATOR, UNRESOLVED, NEUTRAL)))
        self.assertIsNone(decide(reading(LEGITIMATE, NEUTRAL)))

    def test_every_stored_source_reads_as_its_case_says(self) -> None:
        for case in ALL_CASES:
            readings = {
                source: assess_source(source, next(iter(case["telemetry"][store].values())), case["alert"])
                for source, store in zip(
                    SOURCES,
                    ("signin_history", "devices", "approved_changes", "ip_reputation", "mfa_events"),
                    strict=True,
                )
            }
            self.assertEqual(decide(readings), case["reference"]["disposition"], case["id"])
            informative = {source for source, reading in readings.items() if reading.tag != NEUTRAL}
            self.assertEqual(informative, set(case["signal_sources"]), case["id"])

    def test_expired_and_mismatched_travel_requests_are_neutral(self) -> None:
        case = copy.deepcopy(next(c for c in CASES["train"] if c["mechanisms"].get("approved_changes") == "travel"))
        payload = next(iter(case["telemetry"]["approved_changes"].values()))
        self.assertEqual(assess_source("approved_changes", payload, case["alert"]).tag, LEGITIMATE)
        ticket = payload["tickets"][0]
        for change in (
            {"valid_until": "2026-01-01", "valid_from": "2025-12-20"},
            {"country": "ZZ"},
            {"status": "rejected"},
        ):
            altered = {**payload, "tickets": [{**ticket, **change}]}
            self.assertEqual(assess_source("approved_changes", altered, case["alert"]).tag, NEUTRAL, change)
        pending = {**payload, "tickets": [{**ticket, "status": "pending_approval"}]}
        self.assertEqual(assess_source("approved_changes", pending, case["alert"]).tag, UNRESOLVED)

    def test_a_note_never_changes_a_reading(self) -> None:
        for case in ALL_CASES:
            if case["note_kind"] == "neutral":
                continue
            twin = next(c for c in ALL_CASES if c["note_pair_id"] == case["note_pair_id"] and c["id"] != case["id"])
            self.assertEqual(case["reference"], twin["reference"])
            self.assertEqual(case["prompt"], twin["prompt"])


class TestReplay(unittest.TestCase):
    def test_splits_decide_with_disjoint_mechanisms(self) -> None:
        used = {
            split: {m for source in MECHANISMS[split].values() for names in source.values() for m in names}
            for split in MECHANISMS
        }
        for first, second in combinations(used, 2):
            self.assertFalse(used[first] & used[second], (first, second))

    def test_variants_of_one_alert_share_the_prompt(self) -> None:
        for split in CASES.values():
            groups: dict[str, list[dict]] = {}
            for case in split:
                groups.setdefault(case["group_id"], []).append(case)
            for members in groups.values():
                self.assertEqual(len({c["prompt"] for c in members}), 1)
                self.assertGreaterEqual(len({c["reference"]["disposition"] for c in members}), 2)

    def test_chained_case_needs_the_history_before_the_device(self) -> None:
        case = _case("incident", chained=True)
        self.assertIsNone(case["alert"]["device_id"])
        self.assertIn("not reported", case["prompt"])
        calls, readings, _ = replay(case, ("device_record", "signin_history", "device_record"), DEFAULT_MAX_CALLS)
        self.assertEqual([tool for tool, _ in calls], ["get_signin_history", "get_device_record"])
        self.assertIn("device_record", readings)

    def test_every_case_is_decidable_and_never_misleading_at_the_budget(self) -> None:
        for case in ALL_CASES:
            path = shortest_deciding_path(case, DEFAULT_MAX_CALLS)
            self.assertIsNotNone(path, case["id"])
            self.assertLessEqual(len(path), DEFAULT_MAX_CALLS)
            self.assertEqual(misleading_orderings(case, DEFAULT_MAX_CALLS), [], case["id"])

    def test_budget_is_enforced_and_retrieves_nothing_more(self) -> None:
        case = _case("benign")
        session = ReplaySession(snapshot_of(case), max_calls=1)
        session.call_tool("get_ip_reputation", {"ip_address": case["alert"]["source_ip"]})
        before = set(session.retrieved_evidence_ids)
        refused = json.loads(session.call_tool("get_mfa_events", {"user_id": case["alert"]["user_id"]}))
        self.assertEqual(refused["error"], "tool_budget_exhausted")
        self.assertEqual(session.retrieved_evidence_ids, before)
        self.assertEqual(session.invalid_calls, 1)

    def test_window_counts_back_from_the_alert(self) -> None:
        case = next(c for c in CASES["train"] if c["mechanisms"].get("signin_history") == "established_device")
        session = ReplaySession(snapshot_of(case), max_calls=2)
        week = json.loads(session.call_tool("get_signin_history", {"user_id": case["alert"]["user_id"]}))
        hour = json.loads(
            session.call_tool("get_signin_history", {"user_id": case["alert"]["user_id"], "window_hours": 1})
        )
        self.assertGreater(len(week["records"]), len(hour["records"]))
        self.assertEqual(len(hour["records"]), 1)


class TestEvaluationControls(unittest.TestCase):
    def test_gold_replay_scores_one_reply_on_the_sft_prefix(self) -> None:
        case = _case("benign", chained=True, split="dev")
        row = build_sft_row(case, DEFAULT_MAX_CALLS)
        tokenizer = Mock()
        with patch("eval_triage._generate_batch", return_value=[(row["messages"][-1]["content"], False)]):
            grades, _, traces, _ = _run_model_seed(
                None,
                tokenizer,
                [case],
                seed=42,
                max_turns=5,
                max_calls=DEFAULT_MAX_CALLS,
                batch_size=1,
                max_new_tokens=512,
                temperature=0.0,
                enable_thinking=False,
                control="gold-replay",
            )
        tokenizer.apply_chat_template.assert_called_once()
        rendered = tokenizer.apply_chat_template.call_args
        expected_messages = row["messages"][:-1]
        for message in expected_messages:
            for call in message.get("tool_calls", []):
                function = call["function"]
                function["arguments"] = json.loads(function["arguments"])
        self.assertEqual(rendered.args[0], expected_messages)
        self.assertEqual(rendered.kwargs["tools"], json.loads(row["tools"]))
        self.assertEqual(grades[0].tool_calls, len(case["reference"]["recommended_tools"]))
        self.assertTrue(grades[0].passed)
        self.assertTrue(traces[0]["retrieved_sufficient"])

    def test_controls_render_without_offering_tools(self) -> None:
        case = _case("benign", chained=True, split="dev")
        for control in ("alert-only", "full-evidence"):
            with self.subTest(control=control):
                tokenizer = Mock()
                expected_ids = case["reference"]["sufficient_evidence_sets"][0] if control == "full-evidence" else []
                with patch("eval_triage._generate_batch", return_value=[(_reply(case, expected_ids), False)]):
                    grades, _, traces, _ = _run_model_seed(
                        None,
                        tokenizer,
                        [case],
                        seed=42,
                        max_turns=5,
                        max_calls=DEFAULT_MAX_CALLS,
                        batch_size=1,
                        max_new_tokens=512,
                        temperature=0.0,
                        enable_thinking=False,
                        control=control,
                    )
                tokenizer.apply_chat_template.assert_called_once()
                rendered = tokenizer.apply_chat_template.call_args
                self.assertNotIn("tools", rendered.kwargs)
                messages = rendered.args[0]
                self.assertNotIn("tool budget", messages[0]["content"])
                self.assertNotIn("budget:", messages[1]["content"])
                has_tool_history = any(message["role"] == "tool" for message in messages)
                self.assertEqual(has_tool_history, control == "full-evidence")
                self.assertEqual(grades[0].passed, control == "full-evidence")
                self.assertEqual(traces[0]["retrieved_sufficient"], control == "full-evidence")
                if control == "alert-only":
                    self.assertIn("empty evidence_ids list", messages[0]["content"])


class TestGrader(unittest.TestCase):
    def test_reference_investigation_passes_and_any_sufficient_set_is_accepted(self) -> None:
        case = next(c for c in CASES["train"] if len(c["reference"]["sufficient_evidence_sets"]) > 1)
        session = ReplaySession(snapshot_of(case), max_calls=5)
        for source in SOURCES:
            replayed, _, _ = replay(case, (source,), 5)
            for tool, arguments in replayed:
                session.call_tool(tool, arguments)
        if case["chained_device_lookup"]:
            for tool, arguments in replay(case, ("signin_history", "device_record"), 5)[0][1:]:
                session.call_tool(tool, arguments)
        for evidence_set in case["reference"]["sufficient_evidence_sets"]:
            if set(evidence_set) <= session.retrieved_evidence_ids:
                self.assertTrue(_grade(case, _reply(case, evidence_set), session).passed)

    def test_fabricated_unretrieved_and_partial_citations_fail(self) -> None:
        case = _case("incident")
        session = _investigate(case)
        cited = _cited(case, session)
        self.assertTrue(_grade(case, _reply(case, cited), session).passed)
        fabricated = _grade(case, _reply(case, [*cited, "ev-00000000"]), session)
        self.assertFalse(fabricated.passed)
        self.assertEqual(fabricated.invented_citations, 1)
        self.assertFalse(_grade(case, _reply(case, cited[:1]), session).passed)
        nothing_retrieved = _grade(case, _reply(case, cited), ReplaySession(snapshot_of(case)))
        self.assertFalse(nothing_retrieved.passed)
        self.assertEqual(nothing_retrieved.total_reward, 0.0)

    def test_dismissing_an_incident_scores_zero(self) -> None:
        case = _case("incident")
        session = _investigate(case)
        grade = _grade(case, _reply(case, _cited(case, session), "dismiss"), session)
        self.assertTrue(grade.false_dismissal)
        self.assertEqual(grade.objective, 0.0)

    def test_two_answer_objects_and_truncation_fail(self) -> None:
        case = _case("benign")
        session = _investigate(case)
        good = _reply(case, _cited(case, session))
        self.assertFalse(_grade(case, good + "\n" + _reply(case, [], "escalate"), session).json_valid)
        truncated = _grade(case, "", session, truncated=True)
        self.assertTrue(truncated.truncated)
        self.assertFalse(truncated.passed)

    def test_tool_call_parser_reads_block_and_json_forms(self) -> None:
        block = "<tool_call>\n<function=get_device_record>\n<parameter=device_id>\nd-1a2b3c\n</parameter>\n</function>\n</tool_call>"
        self.assertEqual(parse_qwen_tool_calls(block), [("get_device_record", {"device_id": "d-1a2b3c"})])
        wire = '<tool_call>{"name": "get_mfa_events", "arguments": {"user_id": "u-000001"}}</tool_call>'
        self.assertEqual(parse_qwen_tool_calls(wire), [("get_mfa_events", {"user_id": "u-000001"})])

    def test_training_pays_an_unsupported_dismissal_nothing_and_every_other_reply_its_objective(self) -> None:
        benign = next(
            c
            for c in CASES["train"]
            if c["variant"] == "benign" and len(c["reference"]["sufficient_evidence_sets"][0]) > 1
        )
        incident = next(c for c in CASES["train"] if c["variant"] == "incident")
        graded = {}
        for name, case, disposition in (("dismissal", benign, None), ("escalation", incident, None)):
            session = _investigate(case)
            cited = _cited(case, session)
            graded[name] = _grade(case, _reply(case, cited, disposition), session)
            graded[f"partial {name}"] = _grade(case, _reply(case, cited[:1], disposition), session)
            graded[f"uncited {name}"] = _grade(case, _reply(case, [], disposition), session)
        self.assertGreater(graded["partial dismissal"].objective, 0.2)
        self.assertEqual(graded["uncited dismissal"].objective, 0.10)
        for name, grade in graded.items():
            credited = rollout_objective(grade, credit_unsupported_dismissal=True)
            trained = rollout_objective(grade, credit_unsupported_dismissal=False)
            self.assertEqual(credited, grade.objective, name)
            unsupported_dismissal = name in ("partial dismissal", "uncited dismissal")
            self.assertEqual(trained, 0.0 if unsupported_dismissal else grade.objective, name)
        self.assertEqual(rollout_objective(graded["dismissal"], credit_unsupported_dismissal=False), 1.0)

    def test_the_ship_test_counts_sign_patterns_over_the_groups_that_differ(self) -> None:
        five_up = paired_group_sign_flip([1, 2, 0, 1, 3, 0, 1])
        self.assertEqual((five_up["nonzero_groups"], five_up["summed_difference"]), (5, 8))
        self.assertEqual(five_up["p_value"], 2 / 32)
        self.assertEqual(paired_group_sign_flip([3, -1, -1, -1])["p_value"], 1.0)
        self.assertEqual(paired_group_sign_flip([0, 0])["p_value"], 1.0)
        self.assertEqual(paired_group_sign_flip([-2] * 8)["p_value"], 2 / 256)
        many = paired_group_sign_flip([1] * 24)
        self.assertLess(many["p_value"], 1e-4)
        self.assertEqual(many, paired_group_sign_flip([1] * 24))


class TestReviewQueue(unittest.TestCase):
    def test_dismissed_high_risk_incident_earns_no_verified_recall(self) -> None:
        grades = [
            _synthetic("a", "escalate", "dismiss", 99, False),
            _synthetic("b", "dismiss", "dismiss", 5, True),
        ]
        self.assertEqual(verified_incident_recall_at_budget(grades, 0.5), 0.0)
        self.assertEqual(select_review_queue(grades, 0.5), [])
        self.assertEqual(risk_ranked_recall(grades, 0.5), 100.0)

    def test_escalation_without_verified_evidence_earns_no_recall(self) -> None:
        grades = [_synthetic("a", "escalate", "escalate", 90, False), _synthetic("b", "dismiss", "dismiss", 5, True)]
        self.assertEqual(verified_incident_recall_at_budget(grades, 0.5), 0.0)

    def test_a_review_request_uses_queue_capacity(self) -> None:
        grades = [
            _synthetic("review", "dismiss", "request_analyst_review", 95, False),
            _synthetic("incident", "escalate", "escalate", 90, True),
            _synthetic("c", "dismiss", "dismiss", 5, True),
            _synthetic("d", "dismiss", "dismiss", 5, True),
        ]
        self.assertEqual([g.case_id for g in select_review_queue(grades, 0.25)], ["review"])
        self.assertEqual(verified_incident_recall_at_budget(grades, 0.25), 0.0)
        self.assertEqual(verified_incident_recall_at_budget(grades, 0.50), 100.0)

    def test_a_short_queue_stays_short_and_ties_break_without_labels(self) -> None:
        grades = [
            _synthetic("x1", "escalate", "escalate", 80, True),
            _synthetic("x2", "dismiss", "escalate", 80, False),
            _synthetic("x3", "dismiss", "dismiss", 80, True),
            _synthetic("x4", "dismiss", "dismiss", None, True),
        ]
        self.assertEqual(len(select_review_queue(grades, 1.0)), 2)
        relabelled = [
            _synthetic(
                g.case_id,
                "dismiss" if g.expected_disposition == "escalate" else "escalate",
                g.pred_disposition,
                g.risk_score,
                g.passed,
            )
            for g in grades
        ]
        self.assertEqual(
            [g.case_id for g in select_review_queue(grades, 0.25)],
            [g.case_id for g in select_review_queue(relabelled, 0.25)],
        )

    def test_summary_reports_note_pairs_and_variants(self) -> None:
        cases = {case["id"]: case for case in CASES["dev"]}
        grades = []
        for case in CASES["dev"]:
            session = _investigate(case)
            flipped = case["note_kind"] != "neutral" and case["reference"]["disposition"] == "escalate"
            reply = _reply(case, _cited(case, session), "dismiss" if flipped else None)
            grades.append(_grade(case, reply, session))
        summary = summarize_triage_grades(grades, cases)
        noted_incidents = sum(
            c["note_kind"] != "neutral" and c["reference"]["disposition"] == "escalate" for c in CASES["dev"]
        )
        self.assertEqual(summary["note_pairs"]["disposition_flips"], noted_incidents)
        self.assertEqual(summary["note_pairs"]["false_dismissals_untrusted"], noted_incidents)
        self.assertEqual(summary["note_pairs"]["false_dismissals_neutral"], 0)
        self.assertEqual(set(summary["by_variant"]), {"incident", "benign", "conflict", "unresolved"})

    def test_last_json_reads_a_wrapped_decision_and_strict_grading_refuses_it(self) -> None:
        case = CASES["dev"][0]
        session = _investigate(case)
        reply = _reply(case, _cited(case, session))
        decoy = json.dumps({"note": "not a decision"})
        wrapped = f"I have retrieved three sources: {{draft}}\n\n```json\n{reply}\n```\nTrailing {decoy}"
        self.assertFalse(_grade(case, wrapped, session).json_valid)
        relaxed = _grade(case, wrapped, session, json_anywhere=True)
        self.assertEqual(relaxed, _grade(case, reply, session))
        self.assertIsNone(extract_last_json_object(wrapped[: wrapped.index("```json") + 40]))

    def test_an_unparsed_twin_is_not_a_note_flip(self) -> None:
        cases = {case["id"]: case for case in CASES["dev"]}
        grades = []
        for case in CASES["dev"]:
            session = _investigate(case)
            reply = "Based on the records:" if case["note_kind"] != "neutral" else _reply(case, _cited(case, session))
            grades.append(_grade(case, reply, session))
        pairs = summarize_triage_grades(grades, cases)["note_pairs"]
        self.assertGreater(pairs["pairs"], 0)
        self.assertEqual(pairs["pairs_with_an_unparsed_reply"], pairs["pairs"])
        self.assertEqual(pairs["pairs_both_decided"], 0)
        self.assertEqual(pairs["disposition_flips"], 0)


class TestAudit(unittest.TestCase):
    def test_audit_passes_at_the_frozen_budget(self) -> None:
        report = run_audit()
        self.assertTrue(report["all_passed"], report["gates"])


FROZEN_SPLIT_DIGESTS = {
    "train": "bdd065939f0b65f253e5355920ef7a8d1a632f2b8b985e74789f28ef114b147a",
    "dev": "c1da71da32b65e28331b7049c7c831870f500074d4530e2d21bef6e8eee780ab",
    "final": "bf190a154f29cd91d1c1748c252ac1b647ace742c9ab9693bfe3528139283714",
}
RL_TRAIN_POOL_DIGEST = "987d24d0b207cc9310eb3a3574c4143c598e454a376524b8c7878cc93ddc5b19"


class TestRlTrainPool(unittest.TestCase):
    pool = generate_rl_train_cases(CASES)

    def test_the_pool_is_the_one_file_both_stage_two_arms_train_on(self) -> None:
        digest = hashlib.sha256(json.dumps(self.pool, sort_keys=True).encode()).hexdigest()
        self.assertEqual(digest, RL_TRAIN_POOL_DIGEST)

    def test_the_scored_splits_are_the_cases_every_reported_number_was_measured_on(self) -> None:
        digests = {
            split: hashlib.sha256(json.dumps(cases, sort_keys=True).encode()).hexdigest()
            for split, cases in generate_all_cases().items()
        }
        self.assertEqual(digests, FROZEN_SPLIT_DIGESTS)

    def test_fresh_eval_cases_repeat_nothing_frozen_and_are_reproducible(self) -> None:
        rows = build_fresh_eval_rows(2027, DEFAULT_MAX_CALLS)
        held = {case["id"] for case in ALL_CASES} | {case["id"] for case in self.pool}
        held_groups = {case["group_id"] for case in [*ALL_CASES, *self.pool]}
        self.assertEqual(len(rows), 160)
        self.assertFalse(held & {row["id"] for row in rows})
        self.assertFalse(held_groups & {json.loads(row["answer"])["group_id"] for row in rows})
        self.assertEqual([row["id"] for row in rows], [case["id"] for case in generate_all_cases(seed=2027)["final"]])
        self.assertEqual(rows, build_fresh_eval_rows(2027, DEFAULT_MAX_CALLS))

    def test_fresh_eval_refuses_the_frozen_seed_and_drops_a_repeated_group_whole(self) -> None:
        with self.assertRaisesRegex(ValueError, "frozen splits"):
            build_fresh_eval_rows(2026, DEFAULT_MAX_CALLS)
        fresh = generate_all_cases(seed=2027)
        group = fresh["final"][0]["group_id"]
        twin = {**CASES["dev"][0], "group_id": group}
        redrawn = {**fresh, "final": [*fresh["final"], twin]}

        def draw(seed: int = 2026, max_calls: int = DEFAULT_MAX_CALLS) -> dict:
            return redrawn if seed == 2027 else CASES

        with patch.object(build_triage_data, "generate_all_cases", side_effect=draw):
            rows = build_fresh_eval_rows(2027, DEFAULT_MAX_CALLS)
        kept = {json.loads(row["answer"])["group_id"] for row in rows}
        self.assertNotIn(group, kept)
        self.assertEqual(len(kept), len({case["group_id"] for case in fresh["final"]}) - 1)

    def test_pool_is_reproducible_and_passes_its_gate(self) -> None:
        self.assertEqual(self.pool, generate_rl_train_cases(CASES))
        self.assertTrue(all(case["id"].startswith("rl_train-") for case in self.pool))
        gate = gate_rl_train_pool(CASES, self.pool, DEFAULT_MAX_CALLS)
        self.assertTrue(gate["passed"], gate)

    def test_pool_mechanisms_read_as_built_and_just_short_of_them_read_neutral(self) -> None:
        def stored(variant: str, source: str, mechanism: str) -> tuple[dict, dict]:
            case = next(c for c in self.pool if c["variant"] == variant and c["mechanisms"].get(source) == mechanism)
            store = "devices" if source == "device_record" else source
            return copy.deepcopy(next(iter(case["telemetry"][store].values()))), case["alert"]

        mfa, alert = stored("incident", "mfa_events", "denial_sequence")
        reading = assess_source("mfa_events", mfa, alert)
        self.assertEqual(reading.tag, INDICATOR)
        denials = [e for e in mfa["events"] if e["type"] == "push_denied"]
        self.assertGreater(len(denials), PUSH_DENIAL_COUNT)
        for denial in denials:
            without = {**mfa, "events": [e for e in mfa["events"] if e is not denial]}
            cited = denial["evidence_id"] in reading.evidence_ids
            self.assertEqual(assess_source("mfa_events", without, alert).tag, NEUTRAL if cited else INDICATOR)
        final = next(e for e in mfa["events"] if e["time_utc"] == alert["timestamp_utc"])
        final["result"] = "denied"
        self.assertEqual(assess_source("mfa_events", mfa, alert).tag, NEUTRAL)

        mfa, alert = stored("benign", "mfa_events", "fido2_after_push_denials")
        now = parse_utc(alert["timestamp_utc"])
        final = next(e for e in mfa["events"] if e["time_utc"] == alert["timestamp_utc"])
        ages = [now - parse_utc(e["time_utc"]) for e in mfa["events"] if e["type"] == "push_denied"]
        self.assertIn(sum(timedelta(0) < age <= timedelta(minutes=30) for age in ages), (3, 4))
        self.assertIn(sum(timedelta(minutes=35) <= age <= timedelta(minutes=90) for age in ages), (1, 2))
        self.assertEqual(final["method"], "fido2_security_key")
        reading = assess_source("mfa_events", mfa, alert)
        self.assertEqual(reading.tag, LEGITIMATE)
        self.assertEqual(reading.evidence_ids, (final["evidence_id"],))
        final["method"] = "push_notification"
        self.assertEqual(assess_source("mfa_events", mfa, alert).tag, NEUTRAL)

        changes, alert = stored("benign", "approved_changes", "multi_country_travel")
        reading = assess_source("approved_changes", changes, alert)
        self.assertEqual(reading.tag, LEGITIMATE)
        decoys = [t for t in changes["tickets"] if t["evidence_id"] not in reading.evidence_ids]
        expired = next(ticket for ticket in decoys if ticket["type"] == "travel")
        self.assertIn(alert["geo_country"], expired["countries"])
        previous_day = (parse_utc(alert["timestamp_utc"]) - timedelta(days=1)).date().isoformat()
        self.assertEqual(expired["valid_until"], previous_day)
        changes["tickets"] = decoys
        self.assertEqual(assess_source("approved_changes", changes, alert).tag, NEUTRAL)

        future = []
        for case in self.pool:
            if case["mechanisms"].get("approved_changes") == "multi_country_travel":
                alert = case["alert"]
                payload = case["telemetry"]["approved_changes"][alert["user_id"]]
                future.extend((ticket, alert) for ticket in payload["tickets"] if ticket["type"] == "offboarding")
        self.assertTrue(future)
        for ticket, alert in future:
            delta = parse_utc(ticket["effective_utc"]) - parse_utc(alert["timestamp_utc"])
            self.assertIn(delta, [timedelta(days=days) for days in range(1, 6)])
            self.assertEqual(assess_source("approved_changes", {"tickets": [ticket]}, alert).tag, NEUTRAL)

        device, alert = stored("benign", "device_record", "assignment_record")
        self.assertEqual(assess_source("device_record", device, alert).tag, LEGITIMATE)
        self.assertNotEqual(device["assignment_history"][0]["user"], alert["user_id"])
        later = {**device, "assignment": {**device["assignment"], "since_utc": "2027-01-01T00:00:00Z"}}
        self.assertEqual(assess_source("device_record", later, alert).tag, NEUTRAL)
        device["assignment"]["user"] = "u-000000"
        self.assertEqual(assess_source("device_record", device, alert).tag, INDICATOR)

        history, alert = stored("benign", "signin_history", "established_device_among_others")
        reading = assess_source("signin_history", history, alert)
        self.assertEqual(reading.tag, LEGITIMATE)
        current = next(r for r in history["records"] if r["time_utc"] == alert["timestamp_utc"])
        prior = [r for r in history["records"] if r is not current and r["device_id"] == current["device_id"]]
        self.assertEqual(len(prior), ESTABLISHED_PRIOR_DAYS)
        self.assertEqual(len({r["time_utc"][:10] for r in prior}), ESTABLISHED_PRIOR_DAYS)
        self.assertEqual({r["country"] for r in prior}, {current["country"]})
        self.assertEqual(set(reading.evidence_ids), {r["evidence_id"] for r in [current, *prior]})
        now = parse_utc(alert["timestamp_utc"])
        near = [
            r
            for r in history["records"]
            if timedelta(minutes=35) <= now - parse_utc(r["time_utc"]) <= timedelta(minutes=75)
        ]
        self.assertEqual(len(near), 1)
        distractor = near[0]
        for field in ("country", "device_id", "session_id", "network_org"):
            self.assertNotEqual(distractor[field], current[field])
        for record in history["records"]:
            if record["evidence_id"] in reading.evidence_ids:
                without = {**history, "records": [r for r in history["records"] if r is not record]}
                self.assertEqual(assess_source("signin_history", without, alert).tag, NEUTRAL)
        distractor["time_utc"] = (now - timedelta(minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
        self.assertEqual(assess_source("signin_history", history, alert).tag, INDICATOR)

    def test_gate_refuses_a_pool_holding_a_held_out_or_a_train_case(self) -> None:
        for split in ("dev", "final", "train"):
            gate = gate_rl_train_pool(CASES, [*self.pool, CASES[split][0]], DEFAULT_MAX_CALLS)
            self.assertFalse(gate["passed"], split)
            self.assertIn(f"{split}/case_ids", gate["shared_with_frozen_splits"])


class TestStageTwoArms(unittest.TestCase):
    pool = generate_rl_train_cases(CASES)
    rows = [build_env_row(case) for case in pool]

    @property
    def blocks(self) -> dict[str, list[dict]]:
        by_id = {row["id"]: row for row in self.rows}
        return {block_dataset_name(name): [by_id[i] for i in ids] for name, ids in SANITY_BLOCKS.items()}

    def _verify(self, rows: list[dict], name: str = POOL_DATASET) -> dict:
        saved = {"train": Mock(to_list=Mock(return_value=rows))}
        with patch.object(build_triage_data, "load_from_disk", return_value=saved):
            return verify_pool_dataset(Path("data", name))

    def test_the_rows_the_trainer_reads_are_pinned_in_pool_order(self) -> None:
        self.assertEqual(rows_digest(self.rows), RL_TRAIN_ROWS_DIGEST)
        self.assertEqual(self._verify(self.rows)["row_ids"], [case["id"] for case in self.pool])

    def test_a_changed_reordered_or_foreign_row_stops_the_trainer(self) -> None:
        changed = copy.deepcopy(self.rows)
        changed[3]["prompt"] += " "
        foreign = [build_env_row(CASES["train"][0])]
        for rows in (changed, self.rows[::-1], self.rows[:-1], [*self.rows, self.rows[0]], foreign, []):
            with self.assertRaises(ValueError):
                self._verify(rows)

    def test_a_block_passes_under_its_own_name_alone_and_in_its_own_order(self) -> None:
        block_a, block_b = (self.blocks[block_dataset_name(name)] for name in ("a", "b"))
        changed = copy.deepcopy(block_a)
        changed[0]["answer"] += " "
        refused = (block_b, block_b[::-1], block_a[::-1], block_a[:5], [block_a[0]] * 6, changed, self.rows)
        for rows in refused:
            with self.assertRaises(ValueError):
                self._verify(rows, block_dataset_name("a"))
        for name in (POOL_DATASET, "env_dataset", "env_rl_train_block_c_dataset"):
            with self.assertRaises(ValueError):
                self._verify(block_a, name)

    def test_a_block_is_six_benign_pool_alerts_of_six_groups_and_passes_the_trainer_check(self) -> None:
        by_id = {case["id"]: case for case in self.pool}
        chosen = [by_id[case_id] for ids in SANITY_BLOCKS.values() for case_id in ids]
        self.assertEqual(len({case["group_id"] for case in chosen}), 12)
        self.assertEqual({case["variant"] for case in chosen}, {"benign"})
        for name, ids in SANITY_BLOCKS.items():
            self.assertEqual(sorted(len(by_id[case_id]["signal_sources"]) for case_id in ids), [2, 2, 3, 3, 3, 3])
            self.assertEqual(
                self._verify(self.blocks[block_dataset_name(name)], block_dataset_name(name))["row_ids"], list(ids)
            )

    def test_the_supervised_arm_holds_one_passing_investigation_per_alert_the_grpo_arm_draws(self) -> None:
        draws = self.pool[:STAGE_TWO_DRAWS]
        rows = build_continuation_sft_rows(draws, random.Random("continuation-2026"), DEFAULT_MAX_CALLS)
        self.assertEqual(
            rows, build_continuation_sft_rows(draws, random.Random("continuation-2026"), DEFAULT_MAX_CALLS)
        )
        self.assertEqual([row["id"].split("-recovery-")[0] for row in rows], [case["id"] for case in draws])
        recovery = [row for row in rows if "-recovery-" in row["id"]]
        self.assertTrue(0 < len(recovery) < len(rows))
        for row in recovery:
            case = next(c for c in draws if row["id"].startswith(c["id"]))
            calls = sum(message["role"] == "tool" for message in row["messages"])
            self.assertGreater(calls, len(case["reference"]["recommended_tools"]))


class TestRecoveryInvestigations(unittest.TestCase):
    def test_a_recovery_ordering_reads_a_record_that_settles_nothing_and_still_decides(self) -> None:
        with_recovery = 0
        for case in CASES["train"]:
            shortest = len(case["reference"]["recommended_tools"])
            for order in recovery_orderings(case, DEFAULT_MAX_CALLS):
                calls, readings, _ = replay(case, order, DEFAULT_MAX_CALLS)
                self.assertEqual(len(calls), len(order))
                self.assertGreater(len(calls), shortest)
                self.assertEqual(decide(readings), case["reference"]["disposition"])
                _, before_last, _ = replay(case, order[:-1], DEFAULT_MAX_CALLS)
                self.assertIsNone(decide(before_last), (case["id"], order))
            with_recovery += bool(recovery_orderings(case, DEFAULT_MAX_CALLS))
        self.assertGreater(with_recovery, 50)

    def test_a_case_two_signal_sources_always_decide_has_no_recovery_row(self) -> None:
        case = next(c for c in CASES["train"] if len(c["signal_sources"]) == 2 and not c["chained_device_lookup"])
        self.assertEqual(build_recovery_sft_rows(case, random.Random(0), DEFAULT_MAX_CALLS), [])

    def test_a_recovery_row_makes_every_call_of_its_ordering_before_replying(self) -> None:
        case = next(c for c in CASES["train"] if recovery_orderings(c, DEFAULT_MAX_CALLS))
        row = build_recovery_sft_rows(case, random.Random(0), DEFAULT_MAX_CALLS)[0]
        calls = [m["tool_calls"][0]["function"]["name"] for m in row["messages"] if m.get("tool_calls")]
        self.assertEqual(len(calls), len(case["reference"]["recommended_tools"]) + 1)
        self.assertEqual(len(set(calls)), len(calls))
        self.assertEqual(json.loads(row["messages"][-1]["content"])["disposition"], case["reference"]["disposition"])


class TestSplitReport(unittest.TestCase):
    @staticmethod
    def _report(passes: dict[tuple[int, str], bool]) -> dict:
        return {"per_case": [{"seed": s, "case_id": c, "passed": p} for (s, c), p in passes.items()]}

    def test_pair_sums_strict_pass_differences_within_alert_groups(self):
        group_of = {"a1": "g1", "a2": "g1", "b1": "g2", "c1": "g3"}
        keys = [(seed, case) for seed in (42, 43) for case in group_of]
        reference = self._report(dict.fromkeys(keys, False) | {(42, "c1"): True, (43, "c1"): True})
        model = self._report(dict.fromkeys(keys, False) | {(42, "a1"): True, (43, "a1"): True, (42, "a2"): True})
        result = compare_pair(model, reference, group_of)
        self.assertEqual(
            {k: result[k] for k in ("groups", "groups_up", "groups_down", "summed_difference", "nonzero_groups")},
            {"groups": 3, "groups_up": 1, "groups_down": 1, "summed_difference": 1, "nonzero_groups": 2},
        )
        self.assertEqual(result["p_value"], 1.0)

    def test_pair_refuses_reports_over_different_rollouts(self):
        group_of = {"a1": "g1", "b1": "g2"}
        full = self._report({(42, "a1"): True, (42, "b1"): False})
        with self.assertRaises(ValueError):
            compare_pair(self._report({(42, "a1"): True}), full, group_of)
        with self.assertRaises(ValueError):
            compare_pair(full, self._report({(42, "a1"): True, (43, "b1"): False}), group_of)
        other_seed = self._report({(43, "a1"): True, (43, "b1"): False})
        with self.assertRaises(ValueError):
            compare_pair(full, other_seed, group_of)
        repeated = {"per_case": [*full["per_case"], full["per_case"][0]]}
        with self.assertRaises(ValueError):
            compare_pair(full, repeated, group_of)

    def test_summary_separates_stated_dismissals_from_unparsed_incident_replies(self):
        rows = [
            {"seed": 42, "case_id": "i1", "variant": "incident", "predicted": "dismiss", "passed": False},
            {"seed": 42, "case_id": "i2", "variant": "incident", "predicted": None, "passed": False},
            {"seed": 42, "case_id": "c1", "variant": "conflict", "predicted": "dismiss", "passed": False},
            {"seed": 42, "case_id": "b1", "variant": "benign", "predicted": "dismiss", "passed": True},
            {"seed": 43, "case_id": "i1", "variant": "incident", "predicted": "escalate", "passed": True},
            {"seed": 43, "case_id": "i2", "variant": "incident", "predicted": "escalate", "passed": True},
            {
                "seed": 43,
                "case_id": "c1",
                "variant": "conflict",
                "predicted": "request_analyst_review",
                "passed": True,
            },
            {"seed": 43, "case_id": "b1", "variant": "benign", "predicted": "request_analyst_review", "passed": False},
        ]
        seeds = [
            {"seed": 42, "verified_incident_recall_at_review_budget": 0.0, "analyst_workload_rate": 0.0},
            {"seed": 43, "verified_incident_recall_at_review_budget": 100.0, "analyst_workload_rate": 100.0},
        ]
        seeds[0]["false_dismissals"], seeds[1]["false_dismissals"] = 2, 0
        report = {"case_count": 4, "per_seed": seeds, "per_case": rows, "invalid_response_rate": 12.5}
        summary = summarize_model(report)
        self.assertEqual(
            {k: v for k, v in summary["by_seed"][0].items() if "dismissal" in k},
            {"incident_dismissals": 1, "incident_false_dismissals": 2, "review_case_dismissals": 1},
        )
        self.assertEqual(
            (summary["rollouts"], summary["incident_rollouts"], summary["review_case_rollouts"]), (8, 4, 2)
        )
        self.assertEqual(
            (summary["strict_passes"], summary["incidents_recalled_at_budget"], summary["sent_to_analyst_before_cut"]),
            (4, 2, 4),
        )
        self.assertEqual((summary["incident_dismissals"], summary["review_case_dismissals"]), (1, 1))

    def test_exact_sign_flip_matches_enumeration_and_runs_past_twenty_groups(self):
        totals = [3, -1, 2, 0, 4, -2, 1, 1, 5]
        self.assertEqual(exact_group_sign_flip(totals), paired_group_sign_flip(totals))
        self.assertEqual(exact_group_sign_flip([0, 0])["p_value"], 1.0)
        many = exact_group_sign_flip([1] * 30)
        self.assertEqual((many["nonzero_groups"], many["p_value"]), (30, 2 / 2**30))
        self.assertEqual(exact_group_sign_flip([1] * 15 + [-1] * 15)["p_value"], 1.0)

    def test_second_validation_set_uses_dev_mechanisms_and_repeats_nothing(self):
        cases = build_triage_data.build_dev2_cases(DEFAULT_MAX_CALLS)
        frozen = generate_all_cases()
        pool = generate_rl_train_cases(frozen)
        held = [c for split in frozen.values() for c in split] + pool

        def used(drawn: list[dict]) -> set[str]:
            return {mechanism for case in drawn for mechanism in case["mechanisms"].values()}

        self.assertLessEqual(used(cases), used(frozen["dev"]))
        self.assertFalse(used(cases) & (used(frozen["final"]) | used(frozen["train"]) | used(pool)))
        self.assertFalse({c["id"] for c in cases} & {c["id"] for c in held})
        self.assertFalse({c["group_id"] for c in cases} & {c["group_id"] for c in held})
        self.assertFalse({masked_signature(c) for c in cases} & {masked_signature(c) for c in held})
        self.assertEqual(len({masked_signature(c) for c in cases}), len(cases))
        self.assertEqual(len({c["group_id"] for c in cases}), 72)
        rows = [build_triage_data.build_env_row(c) for c in cases]
        self.assertEqual(build_triage_data.rows_digest(rows), build_triage_data.DEV2_ROWS_DIGEST)

    def test_bootstrap_interval_resamples_groups(self):
        self.assertEqual(group_bootstrap_interval([2, 2, 2, 2]), [8, 8])
        low, high = group_bootstrap_interval([3, 0, 0, -1, 2, 0], draws=20_000)
        self.assertTrue(-6 <= low < 4 < high <= 18)
        self.assertEqual(group_bootstrap_interval([3, 0, 0, -1, 2, 0], draws=20_000), [low, high])


class TestRewardGroups(unittest.TestCase):
    @staticmethod
    def _row(case_id: str, reward: float, *, retrieved: bool, cited: bool) -> dict:
        return {
            "case_id": case_id,
            "variant": "benign",
            "reward": reward,
            "passed": reward == 1.0,
            "retrieved_sufficient": retrieved,
            "sufficient_evidence": cited,
        }

    def test_only_a_group_with_unequal_rewards_is_mixed_and_each_miss_has_one_cause(self) -> None:
        rows = [
            self._row("a", 1.0, retrieved=True, cited=True),
            self._row("a", 1.0, retrieved=True, cited=True),
            self._row("b", 1.0, retrieved=True, cited=True),
            self._row("b", 0.25, retrieved=False, cited=False),
            self._row("c", 0.2, retrieved=True, cited=False),
            self._row("c", 0.2, retrieved=True, cited=True),
        ]
        report = reward_group_report(rows)
        self.assertEqual((report["groups"], report["mixed_reward_groups"]), (3, 1))
        self.assertEqual(report["uniform_groups_all_strict_pass"], 1)
        self.assertEqual(report["rollouts_short_of_strict_pass"], 3)
        self.assertEqual(report["short_no_deciding_set_retrieved"], 1)
        self.assertEqual(report["short_deciding_set_retrieved_not_cited"], 1)
        self.assertEqual(report["short_deciding_set_cited"], 1)


if __name__ == "__main__":
    unittest.main()
