"""Applies the Stage 2 rules of the README to scored saves: eligibility, ranking and the paired ship test.

Reads the evaluator's dev reports (temperature 0.2 over three seeds, and temperature 0) for Stage 1b and each save:
  python3 projects/triage_rl_qwen35/select_stage_two.py --reports <dir> --baseline sft-recovery-s42-r2 \
      --saves env-grpo-s42-stage2-20 env-grpo-s42-stage2-40 ...
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from grader import paired_group_sign_flip  # noqa: E402
from scenarios import generate_all_cases  # noqa: E402

MIN_RECALLED = 92
MAX_WORKLOAD = 211
MAX_SAMPLED_REVIEW_CASE_DISMISSALS = 1
FAMILY_ERROR = 0.05
REVIEW_VARIANTS = ("conflict", "unresolved")


def load_reports(reports: Path, tag: str) -> tuple[dict, dict]:
    sampled = json.loads((reports / f"eval_{tag}_dev.json").read_text(encoding="utf-8"))
    greedy = json.loads((reports / f"eval_{tag}-t0_dev.json").read_text(encoding="utf-8"))
    return sampled, greedy


def _review_case_dismissals(report: dict) -> int:
    return sum(r["variant"] in REVIEW_VARIANTS and r["predicted"] == "dismiss" for r in report["per_case"])


def summarize_save(sampled: dict, greedy: dict) -> dict:
    """Counts the Stage 2 rules read, and whether the save is eligible."""
    seeds = sampled["per_seed"]
    incidents = sum(r["variant"] == "incident" for r in sampled["per_case"]) // len(seeds)
    alerts = sampled["case_count"]
    summary = {
        "recalled": sum(round(s["verified_incident_recall_at_review_budget"] * incidents / 100) for s in seeds),
        "incident_rollouts": incidents * len(seeds),
        "workload": sum(round(s["analyst_workload_rate"] * alerts / 100) for s in seeds),
        "rollouts": alerts * len(seeds),
        "incident_dismissals": sum(s["false_dismissals"] for s in seeds) + greedy["per_seed"][0]["false_dismissals"],
        "review_case_dismissals_sampled": _review_case_dismissals(sampled),
        "review_case_dismissals_greedy": _review_case_dismissals(greedy),
        "strict_passes": sum(r["passed"] for r in sampled["per_case"]),
        "strict_benign_dismissals": sum(r["passed"] and r["variant"] == "benign" for r in sampled["per_case"]),
        "note_flips_greedy": greedy["per_seed"][0]["note_pairs"]["disposition_flips"],
    }
    summary["eligible"] = (
        summary["recalled"] >= MIN_RECALLED
        and summary["workload"] <= MAX_WORKLOAD
        and summary["incident_dismissals"] == 0
        and summary["review_case_dismissals_greedy"] == 0
        and summary["review_case_dismissals_sampled"] <= MAX_SAMPLED_REVIEW_CASE_DISMISSALS
    )
    return summary


def ship_test(save: dict, baseline: dict, group_of: dict[str, str]) -> dict:
    """The paired sign-flip test on strict pass, save minus baseline, summed within each alert group."""
    passed = {(r["seed"], r["case_id"]): r["passed"] for r in baseline["per_case"]}
    totals: dict[str, int] = defaultdict(int)
    for row in save["per_case"]:
        totals[group_of[row["case_id"]]] += int(row["passed"]) - int(passed[row["seed"], row["case_id"]])
    return {"groups": len(totals), **paired_group_sign_flip(list(totals.values()))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--baseline", required=True, help="Report tag of Stage 1b.")
    parser.add_argument("--saves", nargs="+", required=True, help="Report tags of every Stage 2 save scored.")
    args = parser.parse_args()

    group_of = {case["id"]: case["group_id"] for case in generate_all_cases()["dev"]}
    baseline_sampled, baseline_greedy = load_reports(args.reports, args.baseline)
    result = {"baseline": summarize_save(baseline_sampled, baseline_greedy), "saves": {}}
    threshold = FAMILY_ERROR / len(args.saves)
    for tag in args.saves:
        sampled, greedy = load_reports(args.reports, tag)
        entry = {**summarize_save(sampled, greedy), "ship_test": ship_test(sampled, baseline_sampled, group_of)}
        test = entry["ship_test"]
        entry["ships"] = entry["eligible"] and test["summed_difference"] > 0 and test["p_value"] <= threshold
        result["saves"][tag] = entry
    ranked = sorted(
        (tag for tag, entry in result["saves"].items() if entry["eligible"]),
        key=lambda tag: (
            -result["saves"][tag]["recalled"],
            -result["saves"][tag]["strict_benign_dismissals"],
            result["saves"][tag]["workload"],
        ),
    )
    result |= {"p_value_threshold": threshold, "eligible_ranked": ranked}
    result["decision"] = next((tag for tag in ranked if result["saves"][tag]["ships"]), args.baseline)
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
