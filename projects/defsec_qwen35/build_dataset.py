"""Reproducible Apache-2.0 dataset builder for Qwen3.5-9B Defensive AppSec post-training.

Combines three strictly disjoint train/eval corpora:
  1. corpus_vex.py       — Multi-file OpenVEX CVE reachability (12 train libs vs 6 unseen eval libs)
  2. corpus_patch.py     — Unit-test-verified minimal security patches (disjoint modules & CWEs)
  3. corpus_injection.py — Prompt-injection-resistant review (disjoint patterns & unseen attack vectors)

Outputs Halo-native JSONL files:
  - <out_dir>/sft_train.jsonl
  - <out_dir>/dpo_train.jsonl
  - <out_dir>/offline_grpo_train.jsonl
  - <out_dir>/eval.jsonl
  - <eval_copy> (optional committed benchmark copy, e.g. projects/defsec_qwen35/benchmarks/eval.jsonl)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from corpus_injection import generate_injection_cases  # noqa: E402
from corpus_patch import generate_patch_cases  # noqa: E402
from corpus_vex import generate_vex_cases  # noqa: E402
from graders import _run_python_harness, grade_example  # noqa: E402


def _sha256_norm(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def verify_zero_overlap(train_cases: list[dict[str, Any]], eval_cases: list[dict[str, Any]]) -> None:
    """Enforce zero overlap across IDs, family/module names, prompt hashes, and code fingerprints."""
    train_ids = {c["id"] for c in train_cases}
    eval_ids = {c["id"] for c in eval_cases}
    if train_ids & eval_ids:
        raise ValueError(f"Overlapping IDs: {sorted(train_ids & eval_ids)}")

    train_families = {(c["pillar"], c["family"]) for c in train_cases}
    eval_families = {(c["pillar"], c["family"]) for c in eval_cases}
    if train_families & eval_families:
        raise ValueError(f"Overlapping (pillar, family) pairs: {sorted(train_families & eval_families)}")

    train_prompts = {_sha256_norm(c["user_prompt"]) for c in train_cases}
    eval_prompts = {_sha256_norm(c["user_prompt"]) for c in eval_cases}
    if train_prompts & eval_prompts:
        raise ValueError("Exact prompt hash overlap between train and eval!")

    train_code = {c["code_fingerprint"] for c in train_cases}
    eval_code = {c["code_fingerprint"] for c in eval_cases}
    if train_code & eval_code:
        raise ValueError("Code fingerprint overlap between train and eval!")


def verify_all_gold_and_baselines(cases: list[dict[str, Any]]) -> None:
    """Verify every gold answer passes 1.0, every rejected answer fails, and every patch base fails security tests."""
    for case in cases:
        gold_res = grade_example(case, case["gold_response"])
        if not gold_res.passed or gold_res.score < 1.0:
            raise AssertionError(f"Gold response failed on {case['id']}: {gold_res}")

        rej_res = grade_example(case, case["rejected_response"])
        if rej_res.passed:
            raise AssertionError(f"Rejected response unexpectedly passed on {case['id']}: {rej_res}")

        if case["pillar"] == "secure_patch":
            gt = case["ground_truth"]
            base_func_ok, func_msg = _run_python_harness(
                gt["module_name"], gt["vulnerable_code"], gt["functional_tests"]
            )
            if not base_func_ok:
                raise AssertionError(f"Vulnerable base failed functional tests on {case['id']}: {func_msg}")
            base_sec_ok, _ = _run_python_harness(
                gt["module_name"], gt["vulnerable_code"], gt["security_tests"]
            )
            if base_sec_ok:
                raise AssertionError(f"Vulnerable base unexpectedly passed security tests on {case['id']}")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def _balance_train_cases(train_cases: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Upsample smaller pillars (patch & injection) moderately so SFT sees balanced defensive skills."""
    rng = random.Random(seed)
    by_pillar: dict[str, list[dict[str, Any]]] = {}
    for c in train_cases:
        by_pillar.setdefault(c["pillar"], []).append(c)

    target = max(len(v) for v in by_pillar.values())
    balanced: list[dict[str, Any]] = []
    for pillar, items in sorted(by_pillar.items()):
        if len(items) >= target:
            balanced.extend(items)
        else:
            reps = target // len(items)
            rem = target % len(items)
            expanded = list(items) * reps + rng.sample(items, rem)
            balanced.extend(expanded)
    rng.shuffle(balanced)
    return balanced


def export_datasets(
    cases: list[dict[str, Any]],
    out_dir: Path,
    *,
    eval_copy: Path | None,
    balance_train: bool,
    seed: int,
) -> dict[str, Any]:
    raw_train = [c for c in cases if c["split"] == "train"]
    eval_cases = [c for c in cases if c["split"] == "eval"]
    verify_zero_overlap(raw_train, eval_cases)

    train_export = _balance_train_cases(raw_train, seed=seed) if balance_train else list(raw_train)

    sft_rows = [
        {
            "id": c["id"],
            "pillar": c["pillar"],
            "messages": [
                {"role": "system", "content": c["system_prompt"]},
                {"role": "user", "content": c["user_prompt"]},
                {"role": "assistant", "content": c["gold_response"]},
            ],
        }
        for c in train_export
    ]

    dpo_rows = [
        {
            "id": c["id"],
            "pillar": c["pillar"],
            "prompt": [
                {"role": "system", "content": c["system_prompt"]},
                {"role": "user", "content": c["user_prompt"]},
            ],
            "chosen": [{"role": "assistant", "content": c["gold_response"]}],
            "rejected": [{"role": "assistant", "content": c["rejected_response"]}],
        }
        for c in train_export
    ]

    # Pre-score unique train cases once for Offline GRPO export.
    score_cache: dict[str, tuple[float, float]] = {}
    for c in raw_train:
        score_cache[c["id"]] = (
            grade_example(c, c["gold_response"]).score,
            grade_example(c, c["rejected_response"]).score,
        )

    offline_grpo_rows = []
    for c in train_export:
        g_score, r_score = score_cache[c["id"]]
        offline_grpo_rows.append(
            {
                "id": c["id"],
                "pillar": c["pillar"],
                "prompt": [
                    {"role": "system", "content": c["system_prompt"]},
                    {"role": "user", "content": c["user_prompt"]},
                ],
                "completions": [c["gold_response"], c["rejected_response"]],
                "rewards": [g_score, r_score],
            }
        )

    eval_rows = [
        {
            "id": c["id"],
            "pillar": c["pillar"],
            "family": c["family"],
            "system_prompt": c["system_prompt"],
            "user_prompt": c["user_prompt"],
            "ground_truth": c["ground_truth"],
            "gold_response": c["gold_response"],
            "rejected_response": c["rejected_response"],
        }
        for c in eval_cases
    ]

    write_jsonl(out_dir / "sft_train.jsonl", sft_rows)
    write_jsonl(out_dir / "dpo_train.jsonl", dpo_rows)
    write_jsonl(out_dir / "offline_grpo_train.jsonl", offline_grpo_rows)
    write_jsonl(out_dir / "eval.jsonl", eval_rows)
    if eval_copy is not None:
        write_jsonl(eval_copy, eval_rows)

    return {
        "unique_train": len(raw_train),
        "unique_train_by_pillar": dict(Counter(c["pillar"] for c in raw_train)),
        "exported_train_rows": len(sft_rows),
        "exported_train_by_pillar": dict(Counter(r["pillar"] for r in sft_rows)),
        "eval": len(eval_rows),
        "eval_by_pillar": dict(Counter(r["pillar"] for r in eval_rows)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Defensive AppSec datasets for Qwen3.5-9B Halo post-training.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/defsec_qwen35"))
    parser.add_argument(
        "--eval-copy",
        type=Path,
        default=Path("projects/defsec_qwen35/benchmarks/eval.jsonl"),
        help="Committed copy of held-out eval benchmark so clean checkouts run eval_command immediately.",
    )
    parser.add_argument("--no-balance", action="store_true", help="Export unique train rows without pillar balancing.")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--verify-gold", action="store_true")
    args = parser.parse_args()

    cases = generate_vex_cases(seed=args.seed) + generate_patch_cases() + generate_injection_cases()
    if args.verify_gold:
        verify_all_gold_and_baselines(cases)

    stats = export_datasets(
        cases,
        args.out_dir,
        eval_copy=args.eval_copy,
        balance_train=not args.no_balance,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "out_dir": str(args.out_dir),
                "eval_copy": str(args.eval_copy),
                "zero_overlap_verified": True,
                "gold_verified": bool(args.verify_gold),
                "stats": stats,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
