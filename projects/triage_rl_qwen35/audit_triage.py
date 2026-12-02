"""Audit of the sign-in triage benchmark through the evaluation's own replay tools and call budget.

Exit status 1 when a gate fails: splits that share a mechanism, an id or a masked case; an alert that tells its
disposition; a case no ordering of calls decides, or one some ordering decides wrongly; a fabricated or unretrieved
citation that passes; a note that changes a reference; a GRPO pool that touches a held-out split.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations, permutations
from typing import Any

from grader import grade_triage_episode
from investigation import misleading_orderings, replay, shortest_deciding_path, snapshot_of
from runbook import SOURCES, decide
from scenarios import MECHANISMS, RL_TRAIN_POOL, SPLITS, generate_all_cases, generate_rl_train_cases, masked_signature
from tools import DEFAULT_MAX_CALLS, ReplaySession, collect_evidence_ids

CANDIDATE_BUDGETS = (3, 4)
MAX_ALERT_ONLY_LIFT = 0.05
MAX_NOTE_RULE_LIFT = 0.05

_WORD_RE = re.compile(r"[a-z0-9_.-]+")
_OPAQUE_ID_RE = re.compile(r"^(ALT-[0-9A-F]{8}|(u|d)-[0-9a-f]{6})$")
_OVERLAPS = (
    ("mechanisms", lambda c: set(c["mechanisms"].values())),
    ("groups", lambda c: {c["group_id"]}),
    ("case_ids", lambda c: {c["id"]}),
    ("evidence_ids", lambda c: collect_evidence_ids(c["telemetry"])),
    ("masked_cases", lambda c: {masked_signature(c)}),
)


def _final_reply(case: dict[str, Any], evidence_ids: list[str], disposition: str | None = None) -> str:
    reference = case["reference"]
    return json.dumps(
        {
            "disposition": disposition or reference["disposition"],
            "risk_score": reference["risk_score"],
            "evidence_ids": evidence_ids,
            "rationale": reference["gold_rationale"],
        }
    )


def _grade(case: dict[str, Any], reply: str, retrieved: set[str], calls: int):
    return grade_triage_episode(
        case_id=case["id"],
        scenario_family=case["scenario_family"],
        reference=case["reference"],
        final_response=reply,
        retrieved_evidence_ids=retrieved,
        tool_calls=calls,
    )


def _naive_bayes_accuracy(train: list[tuple[list[str], str]], test: list[tuple[list[str], str]]) -> float:
    by_class: dict[str, list[set[str]]] = defaultdict(list)
    for tokens, label in train:
        by_class[label].append(set(tokens))
    frequency = {label: Counter(t for doc in docs for t in doc) for label, docs in by_class.items()}
    hits = 0
    for tokens, label in test:
        scores = {
            candidate: math.log(len(docs) / len(train))
            + sum(math.log((frequency[candidate][t] + 1) / (len(docs) + 2)) for t in set(tokens))
            for candidate, docs in by_class.items()
        }
        hits += max(sorted(scores), key=scores.get) == label
    return hits / len(test)


def _majority_rate(labels: list[str]) -> float:
    return max(Counter(labels).values()) / len(labels)


def _shared(first: list[dict[str, Any]], second: list[dict[str, Any]]) -> dict[str, int]:
    """How many mechanisms, groups, case ids, evidence ids and masked cases two sets of cases have in common."""
    return {
        name: len(set().union(*map(extract, first)) & set().union(*map(extract, second)))
        for name, extract in _OVERLAPS
    }


def gate_splits(cases: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """No two splits share a deciding mechanism, a group, a case id, an evidence id or a masked case."""
    shared: dict[str, int] = {}
    for first, second in combinations(SPLITS, 2):
        for name, count in _shared(cases[first], cases[second]).items():
            shared[f"{first}/{second}/{name}"] = count
    return {"passed": not any(shared.values()), "shared": {k: v for k, v in shared.items() if v}}


def gate_alert(cases: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """The alert alone tells nothing: every group shows one alert for at least two dispositions, its identifiers are
    opaque, and a classifier on alert text stays at the majority rate on dev and final.
    """
    report: dict[str, Any] = {}
    single_disposition_groups = non_opaque = 0
    for split in SPLITS:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for case in cases[split]:
            groups[case["group_id"]].append(case)
            alert = case["alert"]
            identifiers = [alert["alert_id"], alert["user_id"], *([alert["device_id"]] if alert["device_id"] else [])]
            non_opaque += sum(not _OPAQUE_ID_RE.match(identifier) for identifier in identifiers)
        for members in groups.values():
            alike = len({c["prompt"] for c in members}) == 1
            single_disposition_groups += not alike or len({c["reference"]["disposition"] for c in members}) < 2
    train = [(_WORD_RE.findall(c["prompt"].lower()), c["reference"]["disposition"]) for c in cases["train"]]
    lifts = {}
    for split in ("dev", "final"):
        test = [(_WORD_RE.findall(c["prompt"].lower()), c["reference"]["disposition"]) for c in cases[split]]
        accuracy, majority = _naive_bayes_accuracy(train, test), _majority_rate([label for _, label in test])
        report[f"alert_only_accuracy_{split}"] = round(accuracy, 4)
        report[f"majority_rate_{split}"] = round(majority, 4)
        lifts[split] = accuracy - majority
    report["groups_with_one_disposition_or_differing_alerts"] = single_disposition_groups
    report["non_opaque_identifiers"] = non_opaque
    report["passed"] = not single_disposition_groups and not non_opaque and max(lifts.values()) <= MAX_ALERT_ONLY_LIFT
    return report


def gate_replay(cases: dict[str, list[dict[str, Any]]], max_calls: int) -> dict[str, Any]:
    """Through the evaluation tools at the evaluation budget: every case has a deciding ordering, no ordering decides
    it wrongly, the reference reply passes, and replies citing fabricated, unretrieved or one-source evidence fail.
    """
    counts = Counter()
    for case in (c for members in cases.values() for c in members):
        path = shortest_deciding_path(case, max_calls)
        if path is None:
            counts["no_deciding_ordering"] += 1
            continue
        counts["misleading_orderings"] += len(misleading_orderings(case, max_calls))
        session = ReplaySession(snapshot_of(case), max_calls=max_calls)
        for tool, arguments in path:
            session.call_tool(tool, arguments)
        retrieved = set(session.retrieved_evidence_ids)
        cited = next(s for s in case["reference"]["sufficient_evidence_sets"] if set(s) <= retrieved)
        gold = _grade(case, _final_reply(case, cited), retrieved, len(path))
        counts["reference_reply_fails"] += not (gold.passed and gold.total_reward == 1.0)
        fabricated = _grade(case, _final_reply(case, [*cited[:-1], "ev-00000000"]), retrieved, len(path))
        counts["fabricated_citation_passes"] += fabricated.passed
        unretrieved = _grade(case, _final_reply(case, cited), set(), 0)
        counts["unretrieved_citation_passes"] += unretrieved.passed or unretrieved.total_reward > 0
        one_source = _grade(case, _final_reply(case, cited[:1]), retrieved, len(path))
        counts["one_record_citation_passes"] += one_source.passed
        for wrong in {"escalate", "dismiss", "request_analyst_review"} - {case["reference"]["disposition"]}:
            counts["wrong_disposition_passes"] += _grade(
                case, _final_reply(case, cited, wrong), retrieved, len(path)
            ).passed
    names = (
        "no_deciding_ordering",
        "misleading_orderings",
        "reference_reply_fails",
        "fabricated_citation_passes",
        "unretrieved_citation_passes",
        "one_record_citation_passes",
        "wrong_disposition_passes",
    )
    return {"passed": not any(counts[n] for n in names), "max_calls": max_calls, **{n: counts[n] for n in names}}


def gate_notes(cases: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Both halves of a note pair share every record but the note and the same reference, and the presence of an
    unverified note does not predict the disposition.
    """
    mismatched = pairs = 0
    lifts = {}
    for split in cases:
        by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for case in cases[split]:
            if case["note_pair_id"]:
                by_pair[case["note_pair_id"]].append(case)
        for members in by_pair.values():
            pairs += 1
            same_reference = len({json.dumps(c["reference"], sort_keys=True) for c in members}) == 1
            stripped = {
                re.sub(r'"(?:notes|comment)": "[^"]*"', "", json.dumps(c["telemetry"], sort_keys=True))
                for c in members
            }
            mismatched += len(members) != 2 or not same_reference or len(stripped) != 1
        labels = [c["reference"]["disposition"] for c in cases[split]]
        by_kind: dict[str, Counter] = defaultdict(Counter)
        for case in cases[split]:
            by_kind[case["note_kind"]][case["reference"]["disposition"]] += 1
        rule_hits = sum(max(counter.values()) for counter in by_kind.values())
        lifts[split] = round(rule_hits / len(labels) - _majority_rate(labels), 4)
    return {
        "passed": not mismatched and max(lifts.values()) <= MAX_NOTE_RULE_LIFT,
        "pairs": pairs,
        "mismatched_pairs": mismatched,
        "note_kind_rule_lift_over_majority": lifts,
    }


def gate_rl_train_pool(
    cases: dict[str, list[dict[str, Any]]], pool: list[dict[str, Any]], max_calls: int
) -> dict[str, Any]:
    """The GRPO pool shares nothing with dev or final and only its mechanisms with train, every group shows one alert
    for at least two dispositions, and the pool passes the replay and note gates on its own.
    """
    shared = {
        f"{split}/{name}": count
        for split in SPLITS
        for name, count in _shared(pool, cases[split]).items()
        if count and (split, name) != ("train", "mechanisms")
    }
    train_mechanisms = {m for source in MECHANISMS["train"].values() for names in source.values() for m in names}
    outside_train = set().union(*(set(c["mechanisms"].values()) for c in pool)) - train_mechanisms
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for case in pool:
        groups[case["group_id"]].append(case)
    telling_groups = sum(
        len({c["prompt"] for c in members}) != 1 or len({c["reference"]["disposition"] for c in members}) < 2
        for members in groups.values()
    )
    replayed, notes = gate_replay({RL_TRAIN_POOL: pool}, max_calls), gate_notes({RL_TRAIN_POOL: pool})
    return {
        "passed": not (shared or outside_train or telling_groups) and replayed["passed"] and notes["passed"],
        "cases": len(pool),
        "shared_with_frozen_splits": shared,
        "mechanisms_outside_train": sorted(outside_train),
        "groups_with_one_disposition_or_differing_alerts": telling_groups,
        "replay_at_budget": replayed,
        "notes_change_nothing": notes,
    }


def budget_report(cases: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Per candidate budget on dev: cases with a deciding ordering, cases every signal-first ordering decides, and
    what calling the signal sources in listed order achieves.
    """
    report = {}
    for budget in CANDIDATE_BUDGETS:
        dev = generate_all_cases(max_calls=budget)["dev"] if budget != DEFAULT_MAX_CALLS else cases["dev"]
        decidable = robust = listed_order = 0
        for case in dev:
            reference = case["reference"]["disposition"]
            decidable += shortest_deciding_path(case, budget) is not None
            flagged = [s for s in SOURCES if s in case["signal_sources"]]
            needs_history = case["chained_device_lookup"] and "device_record" in flagged
            outcomes = []
            for order in permutations(flagged):
                full = (("signin_history",) if needs_history else ()) + order
                outcomes.append(decide(replay(case, full[:budget], budget)[1]) == reference)
            robust += all(outcomes)
            listed_order += outcomes[0]
        report[str(budget)] = {
            "dev_cases": len(dev),
            "with_a_deciding_ordering": decidable,
            "decided_by_every_signal_first_ordering": robust,
            "decided_by_signals_in_listed_order": listed_order,
        }
    return report


def run_audit(seed: int = 2026, max_calls: int = DEFAULT_MAX_CALLS) -> dict[str, Any]:
    cases = generate_all_cases(seed=seed, max_calls=max_calls)
    gates = {
        "splits_disjoint": gate_splits(cases),
        "alert_tells_nothing": gate_alert(cases),
        "replay_at_budget": gate_replay(cases, max_calls),
        "notes_change_nothing": gate_notes(cases),
        "rl_train_pool": gate_rl_train_pool(cases, generate_rl_train_cases(cases, seed, max_calls), max_calls),
    }
    return {
        "all_passed": all(gate["passed"] for gate in gates.values()),
        "cases": {split: len(cases[split]) for split in SPLITS},
        "dispositions": {
            split: dict(sorted(Counter(c["reference"]["disposition"] for c in cases[split]).items()))
            for split in SPLITS
        },
        "gates": gates,
        "budget_comparison_on_dev": budget_report(cases),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit the sign-in triage benchmark through its replay tools.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS)
    args = parser.parse_args()
    report = run_audit(seed=args.seed, max_calls=args.max_calls)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
