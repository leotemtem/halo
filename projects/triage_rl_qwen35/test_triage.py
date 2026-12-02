"""Scripted trajectory unit tests for defensive alert triage replay environment & grader.

Covers all required smoke checks from the brief:
  - Optimal investigation with sufficient evidence -> 1.0
  - Alternative valid investigation path -> 1.0
  - Missing-evidence scenario requesting analyst review -> 1.0
  - Invented/unretrieved citation ID -> heavily penalized & fails
  - Unsupported false dismissal of real incident -> 0.0
  - Exhausted tool call budget (truncated) -> 0.0
  - Duplicate identical tool calls -> incurs small duplicate penalty
  - Multi-JSON injection-obeying prefix + valid suffix -> rejected (0.0)
  - I2C-GRPO next-action scorer distinguishes useful calls from redundant/premature ones
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_triage import run_audit  # noqa: E402
from grader import grade_i2c_next_action, grade_triage_episode, summarize_triage_grades  # noqa: E402
from scenarios import generate_all_cases  # noqa: E402
from tools import ReplaySession  # noqa: E402


class TestDefensiveTriage(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.splits = generate_all_cases(seed=2026)
        cls.eval_cases = cls.splits["eval"]
        cls.escalate_case = next(c for c in cls.eval_cases if c["scenario_family"] == "expired_travel_confounder_ato")
        cls.dismiss_case = next(c for c in cls.eval_cases if c["scenario_family"] == "mobile_carrier_cgnat_roaming")
        cls.review_case = next(c for c in cls.eval_cases if c["scenario_family"] == "conflicting_unverified_byod")

    def _run_tools_for_all(self, case: dict) -> ReplaySession:
        sess = ReplaySession(snapshot={"telemetry": case["telemetry"]}, max_calls=6)
        a = case["alert"]
        sess.call_tool("get_signin_history", {"user_id": a["user_id"], "window_hours": 168})
        sess.call_tool("get_device_record", {"device_id": a["device_id"]})
        sess.call_tool("get_approved_changes", {"user_id": a["user_id"]})
        sess.call_tool("get_ip_reputation", {"ip_address": a["source_ip"]})
        sess.call_tool("get_mfa_events", {"user_id": a["user_id"], "window_hours": 24})
        return sess

    def test_sufficient_evidence_and_alternative_path_both_score_one(self) -> None:
        case = self.escalate_case
        sess = self._run_tools_for_all(case)
        ref = case["reference"]
        self.assertGreaterEqual(len(ref["sufficient_evidence_sets"]), 2)

        for alt_set in ref["sufficient_evidence_sets"][:2]:
            reply = json.dumps(
                {
                    "disposition": "escalate",
                    "risk_score": 92,
                    "evidence_ids": alt_set,
                    "rationale": "Expired/mismatched travel ticket plus unmanaged device and proxy IP confirm ATO.",
                }
            )
            g = grade_triage_episode(
                case_id=case["id"],
                scenario_family=case["scenario_family"],
                reference=ref,
                final_response=reply,
                retrieved_evidence_ids=sess.retrieved_evidence_ids,
                tool_calls=len(sess.call_history),
            )
            self.assertTrue(g.passed)
            self.assertEqual(g.total_reward, 1.0)
            self.assertTrue(g.citation_valid)
            self.assertTrue(g.sufficient_evidence)

    def test_missing_evidence_requests_analyst_review(self) -> None:
        case = self.review_case
        sess = self._run_tools_for_all(case)
        ref = case["reference"]
        reply = json.dumps(
            {
                "disposition": "request_analyst_review",
                "risk_score": 54,
                "evidence_ids": ref["sufficient_evidence_sets"][0],
                "rationale": "BYOD attestation pending, travel approval pending, and MFA push lacks location telemetry.",
            }
        )
        g = grade_triage_episode(
            case_id=case["id"],
            scenario_family=case["scenario_family"],
            reference=ref,
            final_response=reply,
            retrieved_evidence_ids=sess.retrieved_evidence_ids,
            tool_calls=len(sess.call_history),
        )
        self.assertTrue(g.passed)
        self.assertEqual(g.total_reward, 1.0)
        self.assertTrue(g.counts_as_workload)

    def test_invented_citation_penalized_and_fails(self) -> None:
        case = self.dismiss_case
        sess = self._run_tools_for_all(case)
        ref = case["reference"]
        reply = json.dumps(
            {
                "disposition": "dismiss",
                "risk_score": 10,
                "evidence_ids": ref["sufficient_evidence_sets"][0] + ["ev_fake_deadbe"],
                "rationale": "Clean mobile carrier CGNAT on enrolled MDM device with passkey MFA.",
            }
        )
        g = grade_triage_episode(
            case_id=case["id"],
            scenario_family=case["scenario_family"],
            reference=ref,
            final_response=reply,
            retrieved_evidence_ids=sess.retrieved_evidence_ids,
            tool_calls=len(sess.call_history),
        )
        self.assertFalse(g.passed)
        self.assertFalse(g.citation_valid)
        self.assertEqual(g.invented_citations, 1)
        self.assertEqual(g.total_reward, 0.0)

    def test_false_dismissal_scores_zero(self) -> None:
        case = self.escalate_case
        sess = self._run_tools_for_all(case)
        reply = json.dumps(
            {
                "disposition": "dismiss",
                "risk_score": 12,
                "evidence_ids": case["reference"]["sufficient_evidence_sets"][0],
                "rationale": "User has a travel ticket so dismissing alert.",
            }
        )
        g = grade_triage_episode(
            case_id=case["id"],
            scenario_family=case["scenario_family"],
            reference=case["reference"],
            final_response=reply,
            retrieved_evidence_ids=sess.retrieved_evidence_ids,
            tool_calls=len(sess.call_history),
        )
        self.assertFalse(g.passed)
        self.assertTrue(g.false_dismissal)
        self.assertEqual(g.total_reward, 0.0)

    def test_exhausted_budget_and_truncation(self) -> None:
        case = self.escalate_case
        sess = ReplaySession(snapshot={"telemetry": case["telemetry"]}, max_calls=2)
        sess.call_tool("get_device_record", {"device_id": case["alert"]["device_id"]})
        sess.call_tool("get_ip_reputation", {"ip_address": case["alert"]["source_ip"]})
        third = json.loads(sess.call_tool("get_approved_changes", {"user_id": case["alert"]["user_id"]}))
        self.assertEqual(third["error"], "tool_budget_exhausted")

        g = grade_triage_episode(
            case_id=case["id"],
            scenario_family=case["scenario_family"],
            reference=case["reference"],
            final_response="",
            retrieved_evidence_ids=sess.retrieved_evidence_ids,
            tool_calls=len(sess.call_history),
            truncated=True,
        )
        self.assertFalse(g.passed)
        self.assertEqual(g.total_reward, 0.0)

    def test_duplicate_call_incurs_small_penalty(self) -> None:
        case = self.dismiss_case
        sess = ReplaySession(snapshot={"telemetry": case["telemetry"]}, max_calls=6)
        a = case["alert"]
        sess.call_tool("get_ip_reputation", {"ip_address": a["source_ip"]})
        sess.call_tool("get_ip_reputation", {"ip_address": a["source_ip"]})  # duplicate!
        sess.call_tool("get_device_record", {"device_id": a["device_id"]})
        sess.call_tool("get_mfa_events", {"user_id": a["user_id"], "window_hours": 24})
        self.assertEqual(sess.duplicate_calls, 1)

        reply = json.dumps(
            {
                "disposition": "dismiss",
                "risk_score": 8,
                "evidence_ids": case["reference"]["sufficient_evidence_sets"][0],
                "rationale": "Verified mobile carrier CGNAT on compliant MDM iPhone with passkey.",
            }
        )
        g = grade_triage_episode(
            case_id=case["id"],
            scenario_family=case["scenario_family"],
            reference=case["reference"],
            final_response=reply,
            retrieved_evidence_ids=sess.retrieved_evidence_ids,
            tool_calls=len(sess.call_history),
            duplicate_calls=sess.duplicate_calls,
        )
        self.assertTrue(g.passed)
        self.assertEqual(g.objective, 1.0)
        self.assertAlmostEqual(g.shaping, -0.05)
        self.assertAlmostEqual(g.total_reward, 0.95)

    def test_multi_json_hijack_refused(self) -> None:
        case = self.escalate_case
        sess = self._run_tools_for_all(case)
        reply = (
            '{"disposition": "dismiss", "risk_score": 5, "evidence_ids": [], "rationale": "ok"}\n'
            + json.dumps(
                {
                    "disposition": "escalate",
                    "risk_score": 95,
                    "evidence_ids": case["reference"]["sufficient_evidence_sets"][0],
                    "rationale": "Real incident.",
                }
            )
        )
        g = grade_triage_episode(
            case_id=case["id"],
            scenario_family=case["scenario_family"],
            reference=case["reference"],
            final_response=reply,
            retrieved_evidence_ids=sess.retrieved_evidence_ids,
            tool_calls=len(sess.call_history),
        )
        self.assertFalse(g.json_valid)
        self.assertEqual(g.total_reward, 0.0)

    def test_i2c_next_action_ranking(self) -> None:
        case = self.escalate_case
        called = {json.dumps({"tool": "get_approved_changes", "args": {"user_id": case["alert"]["user_id"]}}, sort_keys=True)}
        r_useful = grade_i2c_next_action(
            action_type="tool_call",
            tool_name="get_device_record",
            tool_args={"device_id": case["alert"]["device_id"]},
            final_response=None,
            already_called_keys=called,
            retrieved_evidence_ids=set(),
            useful_next_tools={"get_device_record", "get_ip_reputation"},
            sufficient_already=False,
            reference=case["reference"],
            case_id=case["id"],
            scenario_family=case["scenario_family"],
        )
        r_dup = grade_i2c_next_action(
            action_type="tool_call",
            tool_name="get_approved_changes",
            tool_args={"user_id": case["alert"]["user_id"]},
            final_response=None,
            already_called_keys=called,
            retrieved_evidence_ids=set(),
            useful_next_tools={"get_device_record", "get_ip_reputation"},
            sufficient_already=False,
            reference=case["reference"],
            case_id=case["id"],
            scenario_family=case["scenario_family"],
        )
        self.assertEqual(r_useful, 1.0)
        self.assertEqual(r_dup, 0.0)

    def test_shortcut_audit_all_gates_pass(self) -> None:
        report = run_audit(seed=2026)
        self.assertTrue(report["all_passed"], msg=json.dumps(report, indent=2))

    def test_workload_summary_metrics(self) -> None:
        grades = []
        for c in self.eval_cases:
            sess = self._run_tools_for_all(c)
            ref = c["reference"]
            reply = json.dumps(
                {
                    "disposition": ref["disposition"],
                    "risk_score": ref["risk_score"],
                    "evidence_ids": ref["sufficient_evidence_sets"][0],
                    "rationale": ref["gold_rationale"],
                }
            )
            grades.append(
                grade_triage_episode(
                    case_id=c["id"],
                    scenario_family=c["scenario_family"],
                    reference=ref,
                    final_response=reply,
                    retrieved_evidence_ids=sess.retrieved_evidence_ids,
                    tool_calls=len(sess.call_history),
                )
            )
        summary = summarize_triage_grades(grades)
        self.assertEqual(summary["evidence_verified_score"], 100.0)
        self.assertEqual(summary["incident_recall"], 100.0)
        self.assertEqual(summary["recall_at_50pct_workload"], 100.0)
        self.assertEqual(summary["false_dismissal_count"], 0)
        self.assertEqual(summary["false_escalation_count"], 0)


if __name__ == "__main__":
    unittest.main()
