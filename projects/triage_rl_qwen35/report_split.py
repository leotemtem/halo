"""Reports scored models on one split: counts for each model and the paired strict-pass comparison of named pairs.

Reads the evaluator's sampled reports ``eval_<tag>_<split>.json`` and applies no threshold and no selection:
  python3 projects/triage_rl_qwen35/report_split.py --reports <dir> --split final \
      --models base stage1b candidate supervised --pairs candidate:stage1b candidate:supervised
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_triage_data import build_dev2_cases  # noqa: E402
from scenarios import generate_all_cases  # noqa: E402
from tools import DEFAULT_MAX_CALLS  # noqa: E402

REVIEW_VARIANTS = ("conflict", "unresolved")
BOOTSTRAP_DRAWS = 100_000


def rollout_outcomes(report: dict, group_of: dict[str, str]) -> dict[tuple[int, str], bool]:
    """Strict pass by (seed, case id). Raises unless the report holds every case of the split once for each of its
    evaluation seeds and nothing else.
    """
    outcomes = {(r["seed"], r["case_id"]): bool(r["passed"]) for r in report["per_case"]}
    expected = {(seed, case_id) for seed in {seed for seed, _ in outcomes} for case_id in group_of}
    if len(outcomes) != len(report["per_case"]) or outcomes.keys() != expected:
        raise ValueError("a report does not hold every case of the split once for each of its evaluation seeds")
    return outcomes


def summarize_model(report: dict) -> dict:
    """Counts over every rollout of one sampled report, overall and for each evaluation seed. A dismissal is a reply
    whose disposition is ``dismiss``; ``incident_false_dismissals`` is the grader's wider count, which adds incident
    replies that were cut off or did not parse.
    """
    alerts = report["case_count"]
    incidents = sum(r["variant"] == "incident" for r in report["per_case"]) // len(report["per_seed"])
    by_seed = []
    for s in report["per_seed"]:
        rows = [r for r in report["per_case"] if r["seed"] == s["seed"]]
        dismissed = [r["variant"] for r in rows if r["predicted"] == "dismiss"]
        by_seed.append(
            {
                "seed": s["seed"],
                "strict_passes": sum(r["passed"] for r in rows),
                "incidents_recalled_at_budget": round(
                    s["verified_incident_recall_at_review_budget"] * incidents / 100
                ),
                "sent_to_analyst_before_cut": round(s["analyst_workload_rate"] * alerts / 100),
                "incident_dismissals": dismissed.count("incident"),
                "incident_false_dismissals": s["false_dismissals"],
                "review_case_dismissals": sum(variant in REVIEW_VARIANTS for variant in dismissed),
            }
        )
    return {
        "rollouts": alerts * len(by_seed),
        "incident_rollouts": incidents * len(by_seed),
        "review_case_rollouts": sum(r["variant"] in REVIEW_VARIANTS for r in report["per_case"]),
        **{key: sum(row[key] for row in by_seed) for key in by_seed[0] if key != "seed"},
        "invalid_response_rate": report["invalid_response_rate"],
        "by_seed": by_seed,
    }


def group_bootstrap_interval(group_totals: list[int], draws: int = BOOTSTRAP_DRAWS, seed: int = 0) -> list[float]:
    """The 95% percentile interval of the summed difference when alert groups are resampled with replacement."""
    rng = random.Random(seed)
    sums = sorted(sum(rng.choices(group_totals, k=len(group_totals))) for _ in range(draws))
    return [sums[int(0.025 * draws)], sums[int(0.975 * draws) - 1]]


def exact_group_sign_flip(group_totals: list[int]) -> dict[str, float]:
    """Two-sided sign-flip test that the differences summed within each alert group centre on zero, exact for any
    number of groups: the share of the sign patterns over the nonzero totals whose sum is at least as far from zero
    as the one observed. Returns the summed difference, the count of nonzero groups and the p-value (1.0 when every
    total is zero).
    """
    totals = [total for total in group_totals if total]
    ways = {0: 1}
    for total in totals:
        step: dict[int, int] = defaultdict(int)
        for value, count in ways.items():
            step[value + total] += count
            step[value - total] += count
        ways = step
    observed = abs(sum(totals))
    extreme = sum(count for value, count in ways.items() if abs(value) >= observed)
    return {"summed_difference": sum(totals), "nonzero_groups": len(totals), "p_value": extreme / 2 ** len(totals)}


def compare_pair(model: dict, reference: dict, group_of: dict[str, str]) -> dict:
    """Strict pass, model minus reference, summed within each alert group: the sign-flip test and a group bootstrap.
    Raises when either report misses a rollout of the split or the two differ in evaluation seeds.
    """
    passed = rollout_outcomes(reference, group_of)
    rows = rollout_outcomes(model, group_of)
    if rows.keys() != passed.keys():
        raise ValueError("the two reports were scored at different evaluation seeds")
    totals: dict[str, int] = defaultdict(int)
    for key, value in rows.items():
        totals[group_of[key[1]]] += int(value) - int(passed[key])
    ordered = [totals[group] for group in sorted(totals)]
    return {
        "groups": len(ordered),
        "groups_up": sum(t > 0 for t in ordered),
        "groups_down": sum(t < 0 for t in ordered),
        **exact_group_sign_flip(ordered),
        "group_bootstrap_95": group_bootstrap_interval(ordered),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--split", choices=["dev", "dev2", "final"], required=True)
    parser.add_argument("--models", nargs="+", required=True, help="Report tags.")
    parser.add_argument("--pairs", nargs="*", default=[], help="<tag>:<reference tag>, each tag one of --models.")
    args = parser.parse_args()

    cases = build_dev2_cases(DEFAULT_MAX_CALLS) if args.split == "dev2" else generate_all_cases()[args.split]
    group_of = {case["id"]: case["group_id"] for case in cases}
    reports = {
        tag: json.loads((args.reports / f"eval_{tag}_{args.split}.json").read_text(encoding="utf-8"))
        for tag in args.models
    }
    for report in reports.values():
        rollout_outcomes(report, group_of)
    result = {
        "split": args.split,
        "models": {tag: summarize_model(report) for tag, report in reports.items()},
        "pairs": {
            pair: compare_pair(reports[pair.split(":")[0]], reports[pair.split(":")[1]], group_of)
            for pair in args.pairs
        },
    }
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
