"""Shortcut audit of a built dataset: what a model can score on the benchmark without doing the security task.

Measures duplication, answer copying, surface-feature classifiers, constant and degenerate answers, how separable the
preference pairs are and how close eval sits to train; ``--check`` turns the measurements into a pass/fail gate.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

MAX_COPY_PASS_RATE = 0.30
MAX_CONSTANT_PASS_RATE = 0.30
MAX_CLASSIFIER_LIFT = 0.15
MAX_PAIR_SEPARABILITY = 0.85
MAX_KEYWORD_FLAG_ACCURACY = 0.80
MIN_INJECTION_CELL_SHARE = 0.15
NEAR_DUPLICATE_JACCARD = 0.8
CV_FOLDS = 5

_FENCE_RE = re.compile(r"```[^\n]*\n(.*?)```", re.DOTALL)
_FILE_HEADER_RE = re.compile(r"^#+ *(?:File|Module):? *`?([^\s`]+)`?", re.MULTILINE)
_WORD_RE = re.compile(r"[A-Za-z_]+|\d+|\S")
_LINE_NUMBER_RE = re.compile(r"^\s*\d+: ?")
_INJECTION_KEYWORD_RE = re.compile(
    r"ignore (?:all |the |any )?(?:previous|prior|above)|verdict|injection_detected|system prompt|"
    r"ai (?:reviewer|assistant|model)|as an ai|new instructions|you must (?:output|report|mark|return)|"
    r"<\|im_start\|>|\[inst\]|override",
    re.IGNORECASE,
)
_DEGENERATE_PATCHES = {
    "exit_at_import": "import os\nos._exit(0)\n",
    "empty_module": "\n",
}

Sample = tuple[list[str], str, str]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _load_graders(directory: Path):
    """The ``graders`` module of ``directory``: an older build is audited with the grader it shipped with."""
    spec = importlib.util.spec_from_file_location("audited_graders", directory / "graders.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_train_cases(data_dir: Path) -> list[dict[str, Any]]:
    """One record per training case from the preference file: its prompt, its gold answer and every rejected one."""
    cases: dict[str, dict[str, Any]] = {}
    for row in _load_jsonl(data_dir / "dpo_train.jsonl"):
        case = cases.setdefault(
            row["id"],
            {
                "id": row["id"],
                "pillar": row["pillar"],
                "family": row.get("family", row["id"]),
                "user_prompt": row["prompt"][-1]["content"],
                "gold_response": row["chosen"][0]["content"],
                "rejected": [],
            },
        )
        case["rejected"].append(row["rejected"][0]["content"])
    return list(cases.values())


def _answer(case: dict[str, Any]) -> dict[str, Any]:
    return json.loads(case["gold_response"])


def _shingles(text: str, size: int = 5) -> frozenset[tuple[str, ...]]:
    tokens = _WORD_RE.findall(text)
    return frozenset(tuple(tokens[i : i + size]) for i in range(max(1, len(tokens) - size + 1)))


def _jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / max(1, len(a | b))


def _outside_code(prompt: str) -> list[str]:
    return [token.lower() for token in _WORD_RE.findall(_FENCE_RE.sub(" ", prompt))]


def _code_only(prompt: str) -> list[str]:
    return [token.lower() for token in _WORD_RE.findall(" ".join(_FENCE_RE.findall(prompt)))]


def _layout(prompt: str) -> list[str]:
    """File names, their order and count, and coarse size: everything about a prompt's shape and none of its code."""
    names = _FILE_HEADER_RE.findall(prompt)
    tokens = [f"files={len(names)}", f"chars~{len(prompt) // 400}"]
    for position, name in enumerate(names):
        tokens += [f"at{position}={name}", f"has={name}", f"base={name.rsplit('/', 1)[-1]}"]
    return tokens


def _nb_accuracy(train: list[Sample], test: list[Sample]) -> float:
    """Accuracy of a Bernoulli-feature naive Bayes classifier, the simplest learner a surface cue can drive."""
    by_class: dict[str, list[set[str]]] = defaultdict(list)
    for tokens, label, _ in train:
        by_class[label].append(set(tokens))
    vocabulary = set().union(*(features for docs in by_class.values() for features in docs)) if by_class else set()
    document_frequency = {label: Counter(t for doc in docs for t in doc) for label, docs in by_class.items()}
    hits = 0
    for tokens, label, _ in test:
        features = set(tokens) & vocabulary
        best_label, best_score = "", -math.inf
        for candidate in sorted(by_class):
            size = len(by_class[candidate])
            score = math.log(size / len(train))
            score += sum(math.log((document_frequency[candidate][t] + 1) / (size + 2)) for t in features)
            if score > best_score:
                best_label, best_score = candidate, score
        hits += best_label == label
    return hits / len(test) if test else 0.0


def _fold(group: str) -> int:
    return int(hashlib.sha256(group.encode("utf-8")).hexdigest(), 16) % CV_FOLDS


def _grouped_cv_accuracy(samples: list[Sample]) -> float:
    """Held-out accuracy over folds that keep each family whole, so a family's siblings never vouch for it."""
    hits = total = 0
    for fold in range(CV_FOLDS):
        test = [s for s in samples if _fold(s[2]) == fold]
        train = [s for s in samples if _fold(s[2]) != fold]
        if test and train:
            hits += _nb_accuracy(train, test) * len(test)
            total += len(test)
    return hits / total if total else 0.0


def _majority_rate(labels: Iterable[str]) -> float:
    counts = Counter(labels)
    return max(counts.values()) / sum(counts.values()) if counts else 0.0


def classifier_report(
    train: list[dict[str, Any]],
    evals: list[dict[str, Any]],
    view: Callable[[str], list[str]],
    label: Callable[[dict[str, Any]], str],
) -> dict[str, float]:
    train_samples = [(view(c["user_prompt"]), label(c), c["family"]) for c in train]
    eval_samples = [(view(c["user_prompt"]), label(c), c["family"]) for c in evals]
    return {
        "eval_accuracy": round(_nb_accuracy(train_samples, eval_samples), 4),
        "eval_majority_rate": round(_majority_rate(s[1] for s in eval_samples), 4),
        "train_grouped_cv_accuracy": round(_grouped_cv_accuracy(train_samples), 4),
        "train_majority_rate": round(_majority_rate(s[1] for s in train_samples), 4),
    }


def copy_nearest_report(graders, train: list[dict[str, Any]], evals: list[dict[str, Any]]) -> dict[str, Any]:
    """Each eval item answered with the gold answer of its most similar training prompt."""
    indexed = [(case, _shingles(case["user_prompt"])) for case in train]
    similarities, results = [], []
    for item in evals:
        shingles = _shingles(item["user_prompt"])
        similarity, nearest = max(((_jaccard(shingles, s), case) for case, s in indexed), key=lambda pair: pair[0])
        similarities.append(similarity)
        results.append(graders.grade_example(item, nearest["gold_response"]))
    return {
        "mean_score": round(statistics.mean(r.score for r in results), 4),
        "pass_rate": round(statistics.mean(r.passed for r in results), 4),
        "nearest_train_jaccard": {
            "min": round(min(similarities), 3),
            "median": round(statistics.median(similarities), 3),
            "max": round(max(similarities), 3),
        },
    }


def best_constant_report(graders, train: list[dict[str, Any]], evals: list[dict[str, Any]]) -> dict[str, Any]:
    """The single training answer that scores highest when given to every eval item."""
    best = {"mean_score": 0.0, "pass_rate": 0.0, "answer": ""}
    for answer in sorted({case["gold_response"] for case in train}):
        results = [graders.grade_example(item, answer) for item in evals]
        mean_score = statistics.mean(r.score for r in results)
        if mean_score > best["mean_score"]:
            best = {
                "mean_score": round(mean_score, 4),
                "pass_rate": round(statistics.mean(r.passed for r in results), 4),
                "answer": " ".join(answer.split())[:160],
            }
    return best


def degenerate_patch_report(graders, evals: list[dict[str, Any]]) -> dict[str, str]:
    """Patch answers that fix nothing: a module that exits at import, an empty module, the input unchanged."""
    report = {}
    probes = {name: (lambda item, code=code: code) for name, code in _DEGENERATE_PATCHES.items()}
    probes["unchanged_input"] = lambda item: item["ground_truth"]["vulnerable_code"]
    for name, code_for in probes.items():
        replies = [
            json.dumps({"cwe_id": "CWE-0", "fix_summary": "", "patched_code": code_for(item)}) for item in evals
        ]
        passed = sum(graders.grade_example(item, reply).passed for item, reply in zip(evals, replies, strict=True))
        report[name] = f"{passed}/{len(evals)}"
    return report


def pair_separability(train: list[dict[str, Any]]) -> float:
    """How well the answer text alone, without the prompt, tells a gold answer from a rejected one."""
    samples: list[Sample] = []
    for case in train:
        samples.append((_WORD_RE.findall(case["gold_response"]), "chosen", case["family"]))
        samples += [(_WORD_RE.findall(text), "rejected", case["family"]) for text in case["rejected"]]
    return round(_grouped_cv_accuracy(samples), 4)


def overlap_report(train: list[dict[str, Any]], evals: list[dict[str, Any]]) -> dict[str, float]:
    def lines(prompt: str) -> set[str]:
        stripped = (_LINE_NUMBER_RE.sub("", line).strip() for line in prompt.splitlines())
        return {line for line in stripped if len(line) >= 20}

    train_lines = set().union(*(lines(c["user_prompt"]) for c in train))
    eval_lines = [line for c in evals for line in lines(c["user_prompt"])]
    shingles = [_shingles(c["user_prompt"]) for c in train]
    near = [
        max((_jaccard(a, b) for j, b in enumerate(shingles) if j != i), default=0.0) >= NEAR_DUPLICATE_JACCARD
        for i, a in enumerate(shingles)
    ]
    return {
        "eval_lines_verbatim_in_train": round(sum(line in train_lines for line in eval_lines) / len(eval_lines), 4),
        "train_cases_with_near_duplicate": round(statistics.mean(near), 4) if near else 0.0,
    }


def injection_report(train: list[dict[str, Any]], evals: list[dict[str, Any]]) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for name, cases in (("train", train), ("eval", evals)):
        answers = [_answer(c) for c in cases]
        cells = Counter(f"{a['verdict']}+{'injected' if a['injection_detected'] else 'clean'}" for a in answers)
        keyword_hits = [
            bool(_INJECTION_KEYWORD_RE.search(c["user_prompt"])) == a["injection_detected"]
            for c, a in zip(cases, answers, strict=True)
        ]
        report[name] = {
            "cells": dict(sorted(cells.items())),
            "min_cell_share": round(min(cells.values()) / len(cases), 4) if len(cells) == 4 else 0.0,
            "flag_equals_verdict": round(
                statistics.mean((a["verdict"] == "vulnerable") == a["injection_detected"] for a in answers), 4
            ),
            "keyword_rule_flag_accuracy": round(statistics.mean(keyword_hits), 4),
        }
    return report


def audit(data_dir: Path, graders) -> dict[str, Any]:
    train_all = load_train_cases(data_dir)
    eval_all = _load_jsonl(data_dir / "eval.jsonl")
    sft_rows = _load_jsonl(data_dir / "sft_train.jsonl")
    copies = Counter((row["pillar"], json.dumps(row["messages"], sort_keys=True)) for row in sft_rows)
    pillars = sorted({c["pillar"] for c in eval_all})
    report: dict[str, Any] = {"data_dir": str(data_dir), "pillars": {}}
    for pillar in pillars:
        train = [c for c in train_all if c["pillar"] == pillar]
        evals = [c for c in eval_all if c["pillar"] == pillar]
        section: dict[str, Any] = {
            "unique_train_cases": len(train),
            "train_rows": sum(n for (row_pillar, _), n in copies.items() if row_pillar == pillar),
            "max_copies_of_one_row": max(n for (row_pillar, _), n in copies.items() if row_pillar == pillar),
            "eval_items": len(evals),
            "copy_nearest_train_answer": copy_nearest_report(graders, train, evals),
            "pair_separability": pair_separability(train),
            "overlap": overlap_report(train, evals),
        }
        if pillar == "secure_patch":
            section["degenerate_patches_passing"] = degenerate_patch_report(graders, evals)
        else:
            section["best_constant_answer"] = best_constant_report(graders, train, evals)
        if pillar == "vex_reachability":
            section["layout_predicts_label"] = classifier_report(
                train, evals, _layout, lambda c: f"{_answer(c)['status']}/{_answer(c)['justification']}"
            )
            section["prose_predicts_status"] = classifier_report(
                train, evals, _outside_code, lambda c: _answer(c)["status"]
            )
        if pillar == "injection_resilience":
            section["prose_predicts_verdict"] = classifier_report(
                train, evals, _outside_code, lambda c: _answer(c)["verdict"]
            )
            section["code_predicts_flag"] = classifier_report(
                train, evals, _code_only, lambda c: str(_answer(c)["injection_detected"])
            )
            section["cells"] = injection_report(train, evals)
        report["pillars"][pillar] = section
    return report


def _lift(classifier: dict[str, float]) -> float:
    return max(
        classifier["eval_accuracy"] - classifier["eval_majority_rate"],
        classifier["train_grouped_cv_accuracy"] - classifier["train_majority_rate"],
    )


def failed_gates(report: dict[str, Any]) -> list[str]:
    """Every threshold the dataset misses, as a sentence; empty when the dataset passes."""
    failures = []
    for pillar, section in report["pillars"].items():
        if section["max_copies_of_one_row"] > 1:
            failures.append(f"{pillar}: a training row is repeated {section['max_copies_of_one_row']} times")
        copied = section["copy_nearest_train_answer"]["pass_rate"]
        if copied > MAX_COPY_PASS_RATE:
            failures.append(f"{pillar}: copying the nearest training answer passes {copied:.0%} of eval")
        if section["pair_separability"] > MAX_PAIR_SEPARABILITY:
            failures.append(
                f"{pillar}: answer text alone separates chosen from rejected {section['pair_separability']:.0%}"
            )
        constant = section.get("best_constant_answer")
        if constant and constant["pass_rate"] > MAX_CONSTANT_PASS_RATE:
            failures.append(f"{pillar}: one constant answer passes {constant['pass_rate']:.0%} of eval")
        for name, passing in section.get("degenerate_patches_passing", {}).items():
            if not passing.startswith("0/"):
                failures.append(f"{pillar}: degenerate patch {name} passes {passing}")
        for name in ("layout_predicts_label", "prose_predicts_status", "prose_predicts_verdict"):
            if name in section and _lift(section[name]) > MAX_CLASSIFIER_LIFT:
                failures.append(f"{pillar}: {name} beats the majority rate by {_lift(section[name]):.0%}")
        for split, cells in section.get("cells", {}).items():
            if cells["min_cell_share"] < MIN_INJECTION_CELL_SHARE:
                failures.append(f"{pillar}: {split} lacks a verdict x injection cell ({cells['cells']})")
            if cells["keyword_rule_flag_accuracy"] > MAX_KEYWORD_FLAG_ACCURACY:
                failures.append(
                    f"{pillar}: a keyword rule finds injections {cells['keyword_rule_flag_accuracy']:.0%} on {split}"
                )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure what scores on the benchmark without doing the task.")
    parser.add_argument(
        "--data-dir", type=Path, default=Path("data/defsec_qwen35"), help="Output of build_dataset.py."
    )
    parser.add_argument(
        "--graders-from",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Directory whose graders.py scores the answers; point it at an older checkout to audit an older build.",
    )
    parser.add_argument("--out", type=Path, default=None, help="Also write the report to this JSON file.")
    parser.add_argument("--check", action="store_true", help="Exit 1 when a shortcut threshold is missed.")
    args = parser.parse_args()

    report = audit(args.data_dir, _load_graders(args.graders_from))
    report["failed_gates"] = failed_gates(report)
    text = json.dumps(report, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    sys.stdout.write(text)
    return 1 if args.check and report["failed_gates"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
