"""Applies the README's replication amendment to the step-60 saves of each Stage 2 training seed.

Reads the evaluator's dev reports for Stage 1b and, per seed, the GRPO and supervised step-60 saves:
  python3 projects/triage_rl_qwen35/replicate_stage_two.py --reports <dir> --baseline sft-recovery-s42-r2 \
      --grpo env-grpo-s{seed}-stage2-60 --supervised sft-continuation-s{seed}-60 --candidate-seed 42 --seeds 43 44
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
from select_stage_two import load_reports, summarize_save  # noqa: E402


def group_differences(save: dict, baseline: dict, group_of: dict[str, str]) -> dict[str, int]:
    """Strict-pass differences, save minus baseline, summed within each alert group."""
    passed = {(r["seed"], r["case_id"]): r["passed"] for r in baseline["per_case"]}
    totals = dict.fromkeys(sorted(set(group_of.values())), 0)
    for row in save["per_case"]:
        totals[group_of[row["case_id"]]] += int(row["passed"]) - int(passed[row["seed"], row["case_id"]])
    return totals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reports", type=Path, required=True)
    parser.add_argument("--baseline", required=True, help="Report tag of Stage 1b.")
    parser.add_argument("--grpo", required=True, help="GRPO step-60 report tag, with {seed} for the training seed.")
    parser.add_argument("--supervised", required=True, help="Supervised step-60 report tag, with {seed}.")
    parser.add_argument("--candidate-seed", type=int, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True, help="Replication training seeds.")
    args = parser.parse_args()

    group_of = {case["id"]: case["group_id"] for case in generate_all_cases()["dev"]}
    baseline, _ = load_reports(args.reports, args.baseline)
    pooled: dict[str, int] = defaultdict(int)
    seeds = {}
    for seed in (args.candidate_seed, *args.seeds):
        grpo = summarize_save(*load_reports(args.reports, args.grpo.format(seed=seed)))
        supervised = summarize_save(*load_reports(args.reports, args.supervised.format(seed=seed)))
        differences = group_differences(load_reports(args.reports, args.grpo.format(seed=seed))[0], baseline, group_of)
        for group, difference in differences.items():
            pooled[group] += difference
        seeds[seed] = {
            "role": "candidate" if seed == args.candidate_seed else "replicate",
            "grpo": grpo,
            "supervised_strict_passes": supervised["strict_passes"],
            "summed_difference": sum(differences.values()),
            "group_differences": differences,
            "lift": grpo["eligible"] and sum(differences.values()) > 0,
            "rl_over_matched_exposure": grpo["strict_passes"] > supervised["strict_passes"],
        }
    failed = [
        f"seed {seed}: {check}"
        for seed in args.seeds
        for check in ("lift", "rl_over_matched_exposure")
        if not seeds[seed][check]
    ]
    result = {
        "seeds": seeds,
        "pooled_descriptive": {
            "group_differences": dict(sorted(pooled.items())),
            **paired_group_sign_flip(list(pooled.values())),
        },
        "failed_checks": failed,
        "replicated": not failed,
    }
    print(json.dumps(result, indent=2))  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
