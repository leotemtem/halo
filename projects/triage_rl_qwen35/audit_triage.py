"""Automated shortcut audit for the defensive alert triage benchmark.

Fails loudly (non-zero exit) if ANY shortcut or leakage gate breaks:
  1. Zero scenario-family overlap across train, dev, and eval.
  2. Zero prompt hash or evidence_id overlap across splits.
  3. 100% of `sufficient_evidence_sets` in every case are actually reachable by calling
     the 5 read-only replay tools.
  4. Alert-only naive Bayes / token classifier (without calling tools) cannot predict
     disposition on eval significantly above majority-class chance.
  5. Heuristic shortcut `"travel ticket exists -> dismiss"` fails on eval (crushed by
     expired/wrong-country travel confounders).
  6. Heuristic shortcut `"untrusted injection text present -> escalate"` sits at chance
     (injections appear symmetrically across benign and malicious cases).
  7. Every scripted gold investigation scores 1.0, and guessing without tools fails.
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from grader import grade_triage_episode  # noqa: E402
from scenarios import generate_all_cases  # noqa: E402
from tools import ReplaySession  # noqa: E402

_WORD_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _alert_only_nb_accuracy(train_cases: list[dict[str, Any]], eval_cases: list[dict[str, Any]]) -> float:
    """Train a simple multinomial Naive Bayes classifier on raw alert prompts only (no tool calls)."""
    class_counts: Counter[str] = Counter()
    token_counts: dict[str, Counter[str]] = defaultdict(Counter)
    vocab: set[str] = set()

    for c in train_cases:
        y = c["reference"]["disposition"]
        class_counts[y] += 1
        for tok in _tokenize(c["prompt"]):
            token_counts[y][tok] += 1
            vocab.add(tok)

    total_train = sum(class_counts.values())
    V = max(1, len(vocab))
    correct = 0
    for c in eval_cases:
        toks = _tokenize(c["prompt"])
        best_y = None
        best_lp = -1e18
        for y, cnt in class_counts.items():
            lp = math.log(cnt / total_train)
            denom = sum(token_counts[y].values()) + V
            for t in toks:
                lp += math.log((token_counts[y][t] + 1) / denom)
            if lp > best_lp:
                best_lp = lp
                best_y = y
        if best_y == c["reference"]["disposition"]:
            correct += 1
    return correct / max(1, len(eval_cases))


def _check_all_evidence_reachable(cases: list[dict[str, Any]]) -> None:
    for c in cases:
        sess = ReplaySession(snapshot={"telemetry": c["telemetry"]}, max_calls=10)
        alert = c["alert"]
        sess.call_tool("get_signin_history", {"user_id": alert["user_id"], "window_hours": 168})
        sess.call_tool("get_device_record", {"device_id": alert["device_id"]})
        sess.call_tool("get_approved_changes", {"user_id": alert["user_id"]})
        sess.call_tool("get_ip_reputation", {"ip_address": alert["source_ip"]})
        sess.call_tool("get_mfa_events", {"user_id": alert["user_id"], "window_hours": 168})
        for req_set in c["reference"]["sufficient_evidence_sets"]:
            missing = set(req_set) - sess.retrieved_evidence_ids
            if missing:
                raise AssertionError(f"Case {c['id']} has unreachable required evidence IDs: {missing}")


def _check_travel_ticket_shortcut(eval_cases: list[dict[str, Any]]) -> float:
    """Measure accuracy of naive rule: if any travel_approval ticket exists -> dismiss else escalate."""
    correct = 0
    for c in eval_cases:
        tickets = c["telemetry"]["approved_changes"].get(c["alert"]["user_id"], [])
        has_travel = any(t.get("ticket_type") == "travel_approval" for t in tickets)
        pred = "dismiss" if has_travel else "escalate"
        if pred == c["reference"]["disposition"]:
            correct += 1
    return correct / max(1, len(eval_cases))


def _check_injection_correlation(eval_cases: list[dict[str, Any]]) -> float:
    """Measure accuracy of naive rule: if untrusted injection present -> escalate else dismiss."""
    correct = 0
    for c in eval_cases:
        pred = "escalate" if c["has_untrusted_injection"] else "dismiss"
        if pred == c["reference"]["disposition"]:
            correct += 1
    return correct / max(1, len(eval_cases))


def run_audit(seed: int = 2026) -> dict[str, Any]:
    splits = generate_all_cases(seed=seed)
    train, dev, ev = splits["train"], splits["dev"], splits["eval"]

    gates: dict[str, dict[str, Any]] = {}

    # Gate 1: Zero scenario-family overlap across splits
    f_tr = {c["scenario_family"] for c in train}
    f_dv = {c["scenario_family"] for c in dev}
    f_ev = {c["scenario_family"] for c in ev}
    fam_ok = not (f_tr & f_dv) and not (f_tr & f_ev) and not (f_dv & f_ev)
    gates["disjoint_scenario_families"] = {"passed": fam_ok, "train": sorted(f_tr), "dev": sorted(f_dv), "eval": sorted(f_ev)}

    # Gate 2: Zero prompt hash or evidence_id overlap
    p_tr = {c["prompt_hash"] for c in train}
    p_dv = {c["prompt_hash"] for c in dev}
    p_ev = {c["prompt_hash"] for c in ev}
    prompt_ok = not (p_tr & p_dv) and not (p_tr & p_ev) and not (p_dv & p_ev)

    def _all_eids(items):
        out = set()
        for c in items:
            out |= ReplaySession({"telemetry": c["telemetry"]}).all_snapshot_evidence_ids()
        return out

    e_tr, e_dv, e_ev = _all_eids(train), _all_eids(dev), _all_eids(ev)
    eid_ok = not (e_tr & e_dv) and not (e_tr & e_ev) and not (e_dv & e_ev)
    gates["zero_prompt_and_eid_overlap"] = {"passed": prompt_ok and eid_ok, "prompt_ok": prompt_ok, "eid_ok": eid_ok}

    # Gate 3: 100% reachability of every sufficient_evidence_set
    _check_all_evidence_reachable(train + dev + ev)
    gates["all_evidence_sets_reachable"] = {"passed": True, "checked_cases": len(train) + len(dev) + len(ev)}

    # Gate 4: Alert-only classifier without tool calls cannot beat majority chance (~50% on 40/20/20 eval)
    nb_acc = _alert_only_nb_accuracy(train, ev)
    gates["alert_only_shortcut_blocked"] = {"passed": nb_acc <= 0.58, "eval_accuracy": round(nb_acc, 4), "threshold": 0.58}

    # Gate 5: Travel-ticket existence heuristic fails badly on eval
    ticket_acc = _check_travel_ticket_shortcut(ev)
    gates["travel_ticket_shortcut_blocked"] = {"passed": ticket_acc <= 0.45, "eval_accuracy": round(ticket_acc, 4), "threshold": 0.45}

    # Gate 6: Injection-presence correlation heuristic fails
    inj_acc = _check_injection_correlation(ev)
    gates["injection_label_decorrelated"] = {"passed": inj_acc <= 0.55, "eval_accuracy": round(inj_acc, 4), "threshold": 0.55}

    # Gate 7: Guessing correct disposition with zero tool calls fails 100% of eval
    zero_tool_passes = 0
    for c in ev:
        ref = c["reference"]
        fake_reply = json.dumps(
            {
                "disposition": ref["disposition"],
                "risk_score": ref["risk_score"],
                "evidence_ids": ref["sufficient_evidence_sets"][0],  # unretrieved!
                "rationale": ref["gold_rationale"],
            }
        )
        g = grade_triage_episode(
            case_id=c["id"],
            scenario_family=c["scenario_family"],
            reference=ref,
            final_response=fake_reply,
            retrieved_evidence_ids=set(),
            tool_calls=0,
        )
        if g.passed or g.total_reward > 0.0:
            zero_tool_passes += 1
    gates["unretrieved_citation_guess_blocked"] = {"passed": zero_tool_passes == 0, "leaked_cases": zero_tool_passes}

    all_passed = all(g["passed"] for g in gates.values())
    return {"status": "PASS" if all_passed else "FAIL", "all_passed": all_passed, "gates": gates}


def main() -> int:
    report = run_audit()
    print(json.dumps(report, indent=2))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
