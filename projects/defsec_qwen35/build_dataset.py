"""Builds the training files and the held-out benchmark from the three task generators.

``--verify`` first proves every case: the gold answer passes, every rejected answer fails, each patch case's tests
tell a fix from a non-fix, and train shares no id, family, prompt or code with eval.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from corpus_injection import generate_injection_cases
from corpus_patch import generate_patch_cases, load_patch_specs, verify_patch_spec
from corpus_vex import generate_vex_cases
from graders import grade_example, sandbox_status

PROJECT_DIR = Path(__file__).resolve().parent


def _prompt_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def _message(role: str, content: str) -> dict[str, str]:
    return {"role": role, "content": content}


def _prompt_messages(case: dict[str, Any]) -> list[dict[str, str]]:
    return [_message("system", case["system_prompt"]), _message("user", case["user_prompt"])]


def verify_no_overlap(train_cases: list[dict[str, Any]], eval_cases: list[dict[str, Any]]) -> None:
    """Raises when train and eval share an id, a family, a prompt or a code fingerprint."""
    shared = {
        "ids": {c["id"] for c in train_cases} & {c["id"] for c in eval_cases},
        "families": {(c["pillar"], c["family"]) for c in train_cases}
        & {(c["pillar"], c["family"]) for c in eval_cases},
        "prompts": {_prompt_hash(c["user_prompt"]) for c in train_cases}
        & {_prompt_hash(c["user_prompt"]) for c in eval_cases},
        "code": {c["code_fingerprint"] for c in train_cases} & {c["code_fingerprint"] for c in eval_cases},
    }
    for kind, overlap in shared.items():
        if overlap:
            raise ValueError(f"Train and eval share {len(overlap)} {kind}: {sorted(map(str, overlap))[:5]}")


class AnswerScores:
    """Grader verdicts per answer. The three prompt framings of a patch program share its tests, so one run of the
    harness serves all three.
    """

    def __init__(self) -> None:
        self._cache: dict[tuple[str, str, str], Any] = {}

    def grade(self, case: dict[str, Any], response: str):
        if case["pillar"] != "secure_patch":
            return grade_example(case, response)
        key = (case["split"], case["family"], response)
        if key not in self._cache:
            self._cache[key] = grade_example(case, response)
        return self._cache[key]


def verify_answers(cases: list[dict[str, Any]], scores: AnswerScores) -> None:
    """Raises unless every gold and alternative answer scores a full pass and every rejected answer fails."""
    for case in cases:
        valid = [("gold", case["gold_response"])]
        valid += [(alt["kind"], alt["response"]) for alt in case.get("alt_valid_responses", [])]
        for kind, response in valid:
            result = scores.grade(case, response)
            if not result.passed or result.score < 1.0:
                raise AssertionError(f"{case['id']}: valid answer {kind!r} does not pass: {result}")
        if not case["rejected_responses"]:
            raise AssertionError(f"{case['id']}: no rejected answer")
        for rejected in case["rejected_responses"]:
            if scores.grade(case, rejected["response"]).passed:
                raise AssertionError(f"{case['id']}: rejected answer {rejected['kind']!r} passes")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _sft_row(case: dict[str, Any]) -> dict[str, Any]:
    messages = [*_prompt_messages(case), _message("assistant", case["gold_response"])]
    return {"id": case["id"], "pillar": case["pillar"], "family": case["family"], "messages": messages}


def _dpo_rows(case: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": case["id"],
            "pillar": case["pillar"],
            "family": case["family"],
            "negative_kind": rejected["kind"],
            "prompt": _prompt_messages(case),
            "chosen": [_message("assistant", case["gold_response"])],
            "rejected": [_message("assistant", rejected["response"])],
        }
        for rejected in case["rejected_responses"]
    ]


def _offline_grpo_row(case: dict[str, Any], scores: AnswerScores) -> dict[str, Any]:
    completions = [case["gold_response"]]
    completions += [alt["response"] for alt in case.get("alt_valid_responses", [])]
    completions += [rejected["response"] for rejected in case["rejected_responses"]]
    return {
        "id": case["id"],
        "pillar": case["pillar"],
        "family": case["family"],
        "prompt": _prompt_messages(case),
        "completions": [[_message("assistant", completion)] for completion in completions],
        "rewards": [scores.grade(case, completion).score for completion in completions],
    }


def _eval_row(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": case["id"],
        "pillar": case["pillar"],
        "family": case["family"],
        "tags": {key: str(value).lower() for key, value in sorted(case["tags"].items())},
        "system_prompt": case["system_prompt"],
        "user_prompt": case["user_prompt"],
        "ground_truth": case["ground_truth"],
        "gold_response": case["gold_response"],
        "rejected_response": case["rejected_responses"][0]["response"],
        "rejected_responses": case["rejected_responses"],
    }


def export_datasets(
    cases: list[dict[str, Any]], out_dir: Path, eval_copy: Path | None, scores: AnswerScores
) -> dict[str, Any]:
    """Writes the SFT, preference, offline-RL and benchmark files and returns their counts. Every training row is a
    distinct (prompt, answer) pair: nothing is repeated to balance the tasks.
    """
    train_cases = [c for c in cases if c["split"] == "train"]
    eval_cases = [c for c in cases if c["split"] == "eval"]
    verify_no_overlap(train_cases, eval_cases)

    dpo_rows = [row for case in train_cases for row in _dpo_rows(case)]
    eval_rows = [_eval_row(case) for case in eval_cases]
    write_jsonl(out_dir / "sft_train.jsonl", [_sft_row(case) for case in train_cases])
    write_jsonl(out_dir / "dpo_train.jsonl", dpo_rows)
    write_jsonl(out_dir / "offline_grpo_train.jsonl", [_offline_grpo_row(case, scores) for case in train_cases])
    write_jsonl(out_dir / "eval.jsonl", eval_rows)
    if eval_copy is not None:
        write_jsonl(eval_copy, eval_rows)
    return {
        "train_cases_by_task": dict(sorted(Counter(c["pillar"] for c in train_cases).items())),
        "train_families_by_task": {
            pillar: len({c["family"] for c in train_cases if c["pillar"] == pillar})
            for pillar in sorted({c["pillar"] for c in train_cases})
        },
        "preference_pairs_by_task": dict(sorted(Counter(r["pillar"] for r in dpo_rows).items())),
        "eval_items_by_task": dict(sorted(Counter(c["pillar"] for c in eval_cases).items())),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the defensive AppSec training files and benchmark.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/defsec_qwen35"))
    parser.add_argument(
        "--eval-copy",
        type=Path,
        default=PROJECT_DIR / "benchmarks" / "eval.jsonl",
        help="Committed copy of the benchmark, so a clean checkout can run the eval command.",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--verify", action="store_true", help="Prove every case before writing anything.")
    args = parser.parse_args()

    cases = generate_vex_cases(seed=args.seed) + generate_patch_cases() + generate_injection_cases(seed=args.seed)
    scores = AnswerScores()
    if args.verify:
        for spec in load_patch_specs():
            verify_patch_spec(spec)
        verify_answers(cases, scores)
    stats = export_datasets(cases, args.out_dir, args.eval_copy, scores)
    report = {
        "out_dir": str(args.out_dir),
        "eval_copy": str(args.eval_copy),
        "verified": bool(args.verify),
        "patch_sandbox": sandbox_status(),
        **stats,
    }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
