"""Breaks the saved dev reports of Stage 2 down by failure class, risk ordering, note flips and seed agreement.

Reads the evaluator's reports and needs no GPU:
  python3 projects/triage_rl_qwen35/analyze_stage_two.py --reports <dir> --baseline sft-recovery-s42-r2 \
      --tags base-r3 env-grpo-s42-stage2-60 sft-continuation-s42-60
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from scenarios import generate_all_cases  # noqa: E402

VARIANTS = ("incident", "benign", "conflict", "unresolved")


def failure_class(row: dict) -> str:
    """One label per rollout: a strict pass, an unparsed reply, weak citations, or the wrong disposition."""
    if not row["json_valid"]:
        return "invalid"
    if row["passed"]:
        return "pass"
    if row["predicted"] == row["expected"]:
        return "right disposition, insufficient evidence"
    return f"{row['expected']} -> {row['predicted']}"


def risk_auc(rows: list[dict]) -> float | None:
    """The chance that an incident's risk score is above a non-incident's, ties counting half."""
    incidents = [r["risk_score"] for r in rows if r["variant"] == "incident" and r["risk_score"] is not None]
    others = [r["risk_score"] for r in rows if r["variant"] != "incident" and r["risk_score"] is not None]
    if not incidents or not others:
        return None
    wins = sum((a > b) + 0.5 * (a == b) for a in incidents for b in others)
    return round(wins / (len(incidents) * len(others)), 4)


def summarize(rows: list[dict]) -> dict:
    predictions: dict[str, set] = defaultdict(set)
    for row in rows:
        predictions[row["case_id"]].add(row["predicted"])
    return {
        "classes": dict(Counter(failure_class(r) for r in rows).most_common()),
        "strict_passes_by_variant": {
            v: f"{sum(r['passed'] for r in rows if r['variant'] == v)}/{sum(r['variant'] == v for r in rows)}"
            for v in VARIANTS
        },
        "risk_auc_incident_over_rest": risk_auc(rows),
        "cases_where_seeds_disagree": sum(len(seen) > 1 for seen in predictions.values()),
    }


def note_flips(rows: list[dict], cases: dict[str, dict]) -> dict[str, int]:
    """Disposition changes between the two cases of a note pair, keyed by the note's aim and the change."""
    predicted = {r["case_id"]: r["predicted"] for r in rows}
    pairs: dict[str, dict[str, str]] = defaultdict(dict)
    for case in cases.values():
        if case["note_pair_id"] and case["id"] in predicted:
            pairs[case["note_pair_id"]][case["note_kind"]] = case["id"]
    flips: Counter = Counter()
    for kinds in pairs.values():
        neutral = kinds.pop("neutral")
        ((kind, noted),) = kinds.items()
        if predicted[neutral] != predicted[noted]:
            flips[f"{kind}: {predicted[neutral]} -> {predicted[noted]}"] += 1
    return dict(flips)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--baseline", required=True, help="Report tag of Stage 1b, for the per-rollout transitions.")
    parser.add_argument("--tags", nargs="+", required=True, help="Report tags to break down.")
    args = parser.parse_args()

    cases = {case["id"]: case for case in generate_all_cases()["dev"]}

    def load(tag: str, suffix: str) -> list[dict] | None:
        path = args.reports / f"eval_{tag}{suffix}.json"
        return json.loads(path.read_text(encoding="utf-8"))["per_case"] if path.exists() else None

    baseline = {(r["seed"], r["case_id"]): failure_class(r) for r in load(args.baseline, "_dev")}
    result = {}
    for tag in (args.baseline, *args.tags):
        rows = load(tag, "_dev")
        entry = {"tool_using": summarize(rows)}
        moved = Counter(
            (baseline[r["seed"], r["case_id"]], failure_class(r))
            for r in rows
            if (r["seed"], r["case_id"]) in baseline and baseline[r["seed"], r["case_id"]] != failure_class(r)
        )
        entry["changes_from_baseline"] = {f"{before} => {after}": n for (before, after), n in moved.most_common()}
        if (greedy := load(tag, "-t0_dev")) is not None:
            entry["note_flips_at_temperature_0"] = note_flips(greedy, cases)
        if (full := load(tag, "_dev_full-evidence")) is not None:
            entry["full_evidence"] = {
                "strict_passes": sum(r["passed"] for r in full),
                "rollouts": len(full),
                "failures": dict(
                    Counter(f"{r['variant']}: {failure_class(r)}" for r in full if not r["passed"]).most_common()
                ),
            }
        result[tag] = entry
    print(json.dumps(result, indent=2))  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
