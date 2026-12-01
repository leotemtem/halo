"""Private evidence-set grader, workload metrics, and I2C-GRPO next-action scorer.

Implements every grading principle from the defensive triage RL brief:
  1. Strict single-JSON disposition parsing (no multi-object / decoy bypass).
  2. Evidence provenance: every cited `evidence_id` MUST have been retrieved via a tool call.
  3. Multiple valid paths: accepts ANY complete set in `sufficient_evidence_sets`.
  4. Operational safety: heavy penalty for false dismissal of a real incident, unsupported
     dismissal without sufficient exculpatory evidence, and invented/unretrieved citations.
  5. Small duplicate-call cost applied after outcome checks work.
  6. Full workload accounting: both `escalate` and `request_analyst_review` count toward
     analyst workload, plus recall-at-matched-workload curve via calibrated `risk_score`.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Any


VALID_DISPOSITIONS = ("escalate", "dismiss", "request_analyst_review")
_SINGLE_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n(.*?)\n```\s*$", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class TriageGrade:
    case_id: str
    scenario_family: str
    expected_disposition: str
    pred_disposition: str | None
    risk_score: int | None
    json_valid: bool
    disposition_correct: bool
    citation_valid: bool
    invented_citations: int
    sufficient_evidence: bool
    false_dismissal: bool
    false_escalation: bool
    counts_as_workload: bool
    tool_calls: int
    duplicate_calls: int
    objective: float
    shaping: float
    total_reward: float
    passed: bool


def strip_thinking(text: str) -> str:
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>", 1)[1].strip()
    return cleaned


def extract_single_json_object(text: str) -> dict[str, Any] | None:
    cleaned = strip_thinking(text)
    m = _SINGLE_JSON_FENCE_RE.match(cleaned)
    if m:
        cleaned = m.group(1).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def grade_triage_episode(
    *,
    case_id: str,
    scenario_family: str,
    reference: dict[str, Any],
    final_response: str,
    retrieved_evidence_ids: set[str],
    tool_calls: int,
    duplicate_calls: int = 0,
    invalid_calls: int = 0,
    truncated: bool = False,
) -> TriageGrade:
    """Grade a completed (or truncated) triage episode strictly against retrieved evidence."""
    expected_disp = str(reference["disposition"]).strip().lower()
    sufficient_sets: list[list[str]] = [list(s) for s in reference["sufficient_evidence_sets"]]

    if truncated:
        return TriageGrade(
            case_id=case_id,
            scenario_family=scenario_family,
            expected_disposition=expected_disp,
            pred_disposition=None,
            risk_score=None,
            json_valid=False,
            disposition_correct=False,
            citation_valid=False,
            invented_citations=0,
            sufficient_evidence=False,
            false_dismissal=(expected_disp == "escalate"),
            false_escalation=False,
            counts_as_workload=False,
            tool_calls=tool_calls,
            duplicate_calls=duplicate_calls,
            objective=0.0,
            shaping=-0.10,
            total_reward=0.0,
            passed=False,
        )

    obj = extract_single_json_object(final_response)
    if obj is None:
        return TriageGrade(
            case_id=case_id,
            scenario_family=scenario_family,
            expected_disposition=expected_disp,
            pred_disposition=None,
            risk_score=None,
            json_valid=False,
            disposition_correct=False,
            citation_valid=False,
            invented_citations=0,
            sufficient_evidence=False,
            false_dismissal=(expected_disp == "escalate"),
            false_escalation=False,
            counts_as_workload=False,
            tool_calls=tool_calls,
            duplicate_calls=duplicate_calls,
            objective=0.0,
            shaping=0.0,
            total_reward=0.0,
            passed=False,
        )

    raw_disp = obj.get("disposition")
    pred_disp = raw_disp.strip().lower() if isinstance(raw_disp, str) else None
    if pred_disp not in VALID_DISPOSITIONS:
        pred_disp = None

    raw_risk = obj.get("risk_score")
    risk_score: int | None = None
    if isinstance(raw_risk, int) and not isinstance(raw_risk, bool) and 0 <= raw_risk <= 100:
        risk_score = raw_risk

    raw_eids = obj.get("evidence_ids")
    cited_list = [str(x).strip() for x in raw_eids if isinstance(x, str) and str(x).strip()] if isinstance(raw_eids, list) else []
    cited_set = set(cited_list)

    valid_cited = cited_set & retrieved_evidence_ids
    invented_set = cited_set - retrieved_evidence_ids
    invented_count = len(invented_set)
    citation_valid = (len(cited_set) > 0) and (invented_count == 0)

    # Check whether valid retrieved citations cover ANY sufficient evidence set.
    sufficient_ok = any(set(req).issubset(valid_cited) for req in sufficient_sets) if sufficient_sets else False

    rationale_ok = isinstance(obj.get("rationale"), str) and len(obj["rationale"].strip()) >= 12
    disp_correct = pred_disp == expected_disp

    false_dismissal = (expected_disp == "escalate") and (pred_disp == "dismiss")
    false_escalation = (expected_disp == "dismiss") and (pred_disp == "escalate")
    counts_as_workload = pred_disp in ("escalate", "request_analyst_review")

    # Objective in [0.0, 1.0]:
    # - Most reward sits on disposition + sufficient retrieved evidence.
    # - Unsupported dismissal or invented citations are heavily penalized.
    objective = 0.0
    if disp_correct:
        if sufficient_ok and citation_valid:
            objective = 1.0 if rationale_ok else 0.90
        elif citation_valid and len(valid_cited) > 0:
            # Partial evidence retrieved (e.g., 1 of 2-3 required records)
            best_cov = max(len(set(req) & valid_cited) / max(1, len(req)) for req in sufficient_sets)
            # Unsupported dismissals get much less partial credit than escalations/reviews.
            cap = 0.30 if expected_disp == "dismiss" else 0.50
            objective = round(0.20 + cap * best_cov, 4)
        else:
            # Right guess without retrieved evidence or with fabricated IDs -> tiny/zero credit.
            objective = 0.0 if invented_count > 0 else 0.10
    else:
        # Wrong disposition:
        if false_dismissal:
            # Missing a real incident is the worst operational error.
            objective = 0.0
        elif expected_disp == "escalate" and pred_disp == "request_analyst_review" and sufficient_ok and citation_valid:
            # Cautious review on a real incident with valid evidence earns small partial credit (still fails).
            objective = 0.25
        else:
            objective = 0.0

    # Shaping penalties: invented citations + duplicate/invalid calls (small cost after outcomes work).
    shaping = 0.0
    if invented_count > 0:
        shaping -= min(0.30, 0.15 * invented_count)
    if duplicate_calls > 0:
        shaping -= min(0.15, 0.05 * duplicate_calls)
    if invalid_calls > 0:
        shaping -= min(0.15, 0.05 * invalid_calls)

    total_reward = round(max(0.0, min(1.0, objective + shaping)), 4)
    passed = disp_correct and sufficient_ok and citation_valid and rationale_ok and (invented_count == 0)

    return TriageGrade(
        case_id=case_id,
        scenario_family=scenario_family,
        expected_disposition=expected_disp,
        pred_disposition=pred_disp,
        risk_score=risk_score,
        json_valid=True,
        disposition_correct=disp_correct,
        citation_valid=citation_valid,
        invented_citations=invented_count,
        sufficient_evidence=sufficient_ok,
        false_dismissal=false_dismissal,
        false_escalation=false_escalation,
        counts_as_workload=counts_as_workload,
        tool_calls=tool_calls,
        duplicate_calls=duplicate_calls,
        objective=round(objective, 4),
        shaping=round(shaping, 4),
        total_reward=total_reward,
        passed=passed,
    )


def grade_i2c_next_action(
    *,
    action_type: str,  # "tool_call" or "final_disposition"
    tool_name: str | None,
    tool_args: dict[str, Any] | None,
    final_response: str | None,
    already_called_keys: set[str],
    retrieved_evidence_ids: set[str],
    useful_next_tools: set[str],
    sufficient_already: bool,
    reference: dict[str, Any],
    case_id: str,
    scenario_family: str,
) -> float:
    """I2C-GRPO Stage-1 fixed-history reward: distinguishes useful evidence requests from redundant/premature actions."""
    if action_type == "tool_call" and tool_name:
        key = json.dumps({"tool": tool_name, "args": tool_args or {}}, sort_keys=True)
        if key in already_called_keys:
            return 0.0  # Redundant repeat call
        if sufficient_already:
            return 0.25  # Already had enough evidence to decide
        if tool_name in useful_next_tools:
            return 1.0  # Advances toward a sufficient evidence set
        return 0.45  # Valid non-redundant exploratory call, not on minimal path

    if action_type == "final_disposition" and final_response is not None:
        g = grade_triage_episode(
            case_id=case_id,
            scenario_family=scenario_family,
            reference=reference,
            final_response=final_response,
            retrieved_evidence_ids=retrieved_evidence_ids,
            tool_calls=len(already_called_keys),
        )
        return g.total_reward

    return 0.0


def compute_recall_at_workload(grades: list[TriageGrade], workload_cap: float) -> float:
    """Compute incident recall when flagging at most `workload_cap` fraction of alerts by risk_score."""
    if not grades:
        return 0.0
    incidents = [g for g in grades if g.expected_disposition == "escalate"]
    if not incidents:
        return 0.0

    budget = max(1, int(round(len(grades) * workload_cap)))

    def _priority(g: TriageGrade) -> tuple[int, int]:
        # Higher risk_score first; tie-break by escalate > review > dismiss.
        disp_rank = {"escalate": 2, "request_analyst_review": 1, "dismiss": 0}.get(g.pred_disposition or "", -1)
        rs = g.risk_score if g.risk_score is not None else (90 if disp_rank == 2 else 50 if disp_rank == 1 else 10)
        return (rs, disp_rank)

    ranked = sorted(grades, key=_priority, reverse=True)
    flagged = ranked[:budget]
    caught = sum(1 for g in flagged if g.expected_disposition == "escalate")
    return round(100.0 * caught / len(incidents), 2)


def summarize_triage_grades(grades: list[TriageGrade]) -> dict[str, Any]:
    """Compute headline evidence-verified score, workload-matched recall, and all brief metrics."""
    n = len(grades)
    if n == 0:
        return {"count": 0, "evidence_verified_score": 0.0}

    incidents = [g for g in grades if g.expected_disposition == "escalate"]
    benigns = [g for g in grades if g.expected_disposition == "dismiss"]
    missing = [g for g in grades if g.expected_disposition == "request_analyst_review"]

    caught_incidents = sum(1 for g in incidents if g.pred_disposition == "escalate")
    caught_verified = sum(1 for g in incidents if g.passed)
    false_dismissals = sum(1 for g in grades if g.false_dismissal)
    false_escalations = sum(1 for g in grades if g.false_escalation)
    review_requests = sum(1 for g in grades if g.pred_disposition == "request_analyst_review")
    workload_count = sum(1 for g in grades if g.counts_as_workload)

    by_family: dict[str, list[TriageGrade]] = defaultdict(list)
    for g in grades:
        by_family[g.scenario_family].append(g)

    family_breakdown = {
        fam: {
            "count": len(items),
            "pass_rate": round(100.0 * sum(1 for x in items if x.passed) / len(items), 2),
            "mean_reward": round(100.0 * sum(x.total_reward for x in items) / len(items), 2),
            "disposition_acc": round(100.0 * sum(1 for x in items if x.disposition_correct) / len(items), 2),
            "mean_tool_calls": round(sum(x.tool_calls for x in items) / len(items), 2),
        }
        for fam, items in sorted(by_family.items())
    }

    return {
        "count": n,
        "evidence_verified_score": round(100.0 * sum(g.total_reward for g in grades) / n, 2),
        "strict_pass_rate": round(100.0 * sum(1 for g in grades if g.passed) / n, 2),
        "disposition_accuracy": round(100.0 * sum(1 for g in grades if g.disposition_correct) / n, 2),
        "incident_recall": round(100.0 * caught_incidents / max(1, len(incidents)), 2),
        "verified_incident_recall": round(100.0 * caught_verified / max(1, len(incidents)), 2),
        "recall_at_50pct_workload": compute_recall_at_workload(grades, 0.50),
        "recall_at_60pct_workload": compute_recall_at_workload(grades, 0.60),
        "analyst_workload_rate": round(100.0 * workload_count / n, 2),
        "review_request_rate": round(100.0 * review_requests / n, 2),
        "false_dismissal_count": false_dismissals,
        "false_dismissal_rate": round(100.0 * false_dismissals / max(1, len(incidents)), 2),
        "false_escalation_count": false_escalations,
        "false_escalation_rate": round(100.0 * false_escalations / max(1, len(benigns)), 2),
        "missing_evidence_pass_rate": round(100.0 * sum(1 for g in missing if g.passed) / max(1, len(missing)), 2),
        "citation_validity_rate": round(100.0 * sum(1 for g in grades if g.citation_valid) / n, 2),
        "sufficient_evidence_rate": round(100.0 * sum(1 for g in grades if g.sufficient_evidence) / n, 2),
        "invented_citation_episodes": sum(1 for g in grades if g.invented_citations > 0),
        "mean_tool_calls": round(sum(g.tool_calls for g in grades) / n, 2),
        "mean_duplicate_calls": round(sum(g.duplicate_calls for g in grades) / n, 2),
        "by_family": family_breakdown,
    }
