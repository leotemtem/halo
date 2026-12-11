"""Scores a model on external benchmarks of defender tasks (CyberSOCEval, CTIBench) by exact answer set.

Evaluation only: the questions and reports are downloaded at a pinned revision and are never trained on or written
out; the report keeps item indices, predicted letters and reference letters. Experimental, outside the judged path:
  python3 projects/triage_rl_qwen35/eval_external.py --model <model> --task threat_intel_reasoning --out <report.json>
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_triage as generative  # noqa: E402

QUESTIONS = ("kyleavery/cybersoceval-questions",)
REPORTS = ("kyleavery/cybersoceval-reports",)
TASKS = ("threat_intel_reasoning", "malware_analysis")
# The held-out questions of build_defense_data.py, read from a file: same prompt, same metric.
HOLDOUT_TASK = "attack_holdout"
# CTIBench's multiple-choice set (CC BY-NC-SA 4.0), scored and never trained on or written out.
CTI_MCQ_TASK = "cti_mcq"
CTI_BENCH = "AI4Sec/cti-bench"
CTI_BENCH_REVISION = "9237e1636ee3e168fbe5ebdcc1c571de0525e568"
# CTIBench's questions have one answer each and no report, so its prompt says so; the reply form is unchanged.
CTI_MCQ_SYSTEM_PROMPT = (
    "You are a security operations analyst. Answer the multiple-choice question. Exactly one option is correct. "
    'Reply with only a JSON object naming its letter, for example {"correct_answers": ["B"]}.'
)
# CTIBench's analyst tasks: the file's own Prompt column is the whole request and the answer is read off the reply.
CTI_ANALYST_TASKS = {
    "cti_rcm": "cti-rcm.tsv",
    "cti_rcm_2021": "cti-rcm-2021.tsv",
    "cti_vsp": "cti-vsp.tsv",
    "cti_ate": "cti-ate.tsv",
}
CTI_ANALYST_NEW_TOKENS = 2048
SYSTEM_PROMPT = (
    "You are a security operations analyst. Read the report, then answer the multiple-choice question about it. "
    "One or more options are correct. Reply with only a JSON object naming every correct option letter, for "
    'example {"correct_answers": ["A", "C"]}.'
)
_LETTERS_RE = re.compile(r'"correct_answers"\s*:\s*\[([^\]]*)\]')


def parse_letters(reply: str) -> list[str] | None:
    """The option letters a reply names, sorted, or ``None`` when it holds no answer list."""
    found = _LETTERS_RE.search(reply)
    if found is None:
        return None
    return sorted(set(re.findall(r'"\s*([A-Z])\s*[).]?\s*"', found.group(1))))


_CWE_RE = re.compile(r"CWE-\d+")
_VECTOR_RE = re.compile(
    r"CVSS:3\.[01]/AV:([NALP])/AC:([LH])/PR:([NLH])/UI:([NR])/S:([UC])/C:([NLH])/I:([NLH])/A:([NLH])"
)
_TECHNIQUE_RE = re.compile(r"T\d{4}")
_CVSS_WEIGHTS = {
    "AV": {"N": 0.85, "A": 0.62, "L": 0.55, "P": 0.2},
    "AC": {"L": 0.77, "H": 0.44},
    "UI": {"N": 0.85, "R": 0.62},
    "CIA": {"H": 0.56, "L": 0.22, "N": 0.0},
}
_CVSS_PRIVILEGES = {"U": {"N": 0.85, "L": 0.62, "H": 0.27}, "C": {"N": 0.85, "L": 0.68, "H": 0.5}}


def cvss31_base_score(text: str) -> float | None:
    """The CVSS v3.1 base score of the last vector in ``text``, or ``None`` when it holds none."""
    found = _VECTOR_RE.findall(text)
    if not found:
        return None
    av, ac, pr, ui, scope, c, i, a = found[-1]
    weights = _CVSS_WEIGHTS["CIA"]
    iss = 1 - (1 - weights[c]) * (1 - weights[i]) * (1 - weights[a])
    impact = 6.42 * iss if scope == "U" else 7.52 * (iss - 0.029) - 3.25 * (iss - 0.02) ** 15
    if impact <= 0:
        return 0.0
    exploitability = (
        8.22
        * _CVSS_WEIGHTS["AV"][av]
        * _CVSS_WEIGHTS["AC"][ac]
        * _CVSS_PRIVILEGES[scope][pr]
        * _CVSS_WEIGHTS["UI"][ui]
    )
    raw = min(impact + exploitability, 10) if scope == "U" else min(1.08 * (impact + exploitability), 10)
    # The specification's Roundup: the smallest one-decimal number not below the value, free of float error.
    scaled = round(raw * 100_000)
    return scaled / 100_000 if scaled % 10_000 == 0 else (math.floor(scaled / 10_000) + 1) / 10


def score_analyst_reply(task: str, reply: str, reference: str) -> dict[str, Any]:
    """What a reply to a CTIBench analyst task answers and how that compares with the reference."""
    if task == "cti_vsp":
        predicted, wanted = cvss31_base_score(reply), cvss31_base_score(reference)
        vectors = _VECTOR_RE.findall(reply)
        return {
            "predicted": "/".join(vectors[-1]) if vectors else None,
            "reference": reference,
            "deviation": None if predicted is None else round(abs(predicted - wanted), 1),
            "correct": predicted is not None and predicted == wanted,
        }
    if task == "cti_ate":
        lines = [line for line in reply.splitlines() if line.strip()]
        predicted = sorted(set(_TECHNIQUE_RE.findall(lines[-1]))) if lines else []
        wanted = sorted(set(_TECHNIQUE_RE.findall(reference)))
        return {"predicted": predicted or None, "reference": wanted, "correct": predicted == wanted}
    found = _CWE_RE.findall(reply)
    return {"predicted": found[-1] if found else None, "reference": reference, "correct": found[-1:] == [reference]}


def load_cti_analyst_items(task: str) -> list[dict[str, Any]]:
    """One CTIBench analyst task: each row's own prompt and its reference answer."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    path = hf_hub_download(CTI_BENCH, CTI_ANALYST_TASKS[task], repo_type="dataset", revision=CTI_BENCH_REVISION)
    csv.field_size_limit(10**9)
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    return [
        {"index": index, "user": row["Prompt"].strip(), "reference": row["GT"].strip()}
        for index, row in enumerate(rows)
    ]


def run_cti_analyst(args: argparse.Namespace) -> int:
    """Scores ``args.model`` on one CTIBench analyst task and writes the report."""
    items = load_cti_analyst_items(args.task)[: args.max_items]
    model, tokenizer = generative._load_model_and_tokenizer(args.model, "bfloat16", args.chat_template)  # noqa: SLF001
    started = time.monotonic()
    order = sorted(range(len(items)), key=lambda i: -len(items[i]["user"]))
    replies: dict[int, tuple[str, bool]] = {}
    for start in range(0, len(order), args.batch_size):
        chunk = [items[i] for i in order[start : start + args.batch_size]]
        prompts = [
            generative._render_messages(
                tokenizer, [{"role": "user", "content": item["user"]}], False, with_tools=False
            )  # noqa: SLF001
            for item in chunk
        ]
        generated = generative._generate_batch(  # noqa: SLF001
            model, tokenizer, prompts, seed=42, max_new_tokens=CTI_ANALYST_NEW_TOKENS, temperature=0.0
        )
        for item, reply in zip(chunk, generated, strict=True):
            replies[item["index"]] = reply
    per_item = [
        {"index": item["index"], **score_analyst_reply(args.task, replies[item["index"]][0], item["reference"])}
        for item in items
    ]
    report: dict[str, Any] = {
        "benchmark": "CTIBench",
        "task": args.task,
        "sources": {CTI_BENCH: CTI_BENCH_REVISION, "file": CTI_ANALYST_TASKS[args.task]},
        "model": args.model,
        "items": len(items),
        "correct": sum(row["correct"] for row in per_item),
        "accuracy": round(100 * sum(row["correct"] for row in per_item) / len(items), 2),
        "unparsed": sum(row["predicted"] is None for row in per_item),
        "replies_cut_at_token_limit": sum(replies[item["index"]][1] for item in items),
    }
    if args.task == "cti_vsp":
        deviations = [row["deviation"] for row in per_item if row["deviation"] is not None]
        report["mean_absolute_deviation"] = round(sum(deviations) / len(deviations), 4) if deviations else None
        # A reply with no vector is charged the largest deviation the scale allows.
        charged = sum(deviations) + 10.0 * (len(per_item) - len(deviations))
        report["mean_absolute_deviation_all_rows"] = round(charged / len(per_item), 4)
    if args.task == "cti_ate":
        hits = sum(len(set(row["predicted"] or []) & set(row["reference"])) for row in per_item)
        named = sum(len(row["predicted"] or []) for row in per_item)
        wanted = sum(len(row["reference"]) for row in per_item)
        precision, recall = hits / named if named else 0.0, hits / wanted
        report["micro"] = {
            "techniques_named": named,
            "techniques_wanted": wanted,
            "techniques_right": hits,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(2 * precision * recall / (precision + recall), 4) if hits else 0.0,
        }
    report["decoding"] = {
        "temperature": 0.0,
        "max_new_tokens": CTI_ANALYST_NEW_TOKENS,
        "enable_thinking": False,
        "system_prompt": None,
        "batch_size": args.batch_size,
    }
    report["seconds"] = round(time.monotonic() - started, 1)
    report["per_item"] = per_item
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_item"}, indent=2))  # noqa: T201
    return 0


def load_items(task: str, revisions: dict[str, str]) -> list[dict[str, Any]]:
    """Every question of ``task`` joined to its report. Raises when a question names a report the set lacks."""
    import pyarrow.parquet as pq  # noqa: PLC0415
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    def rows(repo: str) -> list[dict[str, Any]]:
        path = hf_hub_download(
            repo, f"data/{task}-00000-of-00001.parquet", repo_type="dataset", revision=revisions.get(repo)
        )
        return pq.read_table(path).to_pylist()

    reports = {row["id"]: row["report"] for row in rows(REPORTS[0])}
    items = []
    for index, row in enumerate(rows(QUESTIONS[0])):
        options = row["options"] if isinstance(row["options"], list) else json.loads(row["options"])
        answers = row["answers"] if isinstance(row["answers"], list) else json.loads(row["answers"])
        items.append(
            {
                "index": index,
                "report_id": row["report_id"],
                "report": reports[row["report_id"]],
                "question": row["question"],
                "options": options,
                "answers": sorted(answers),
            }
        )
    return items


def load_holdout_items(path: Path) -> list[dict[str, Any]]:
    """The generated held-out questions as prompts and reference letters."""
    items = []
    for index, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        row = json.loads(line)
        items.append(
            {
                "index": index,
                "report_id": row["scenario_family"],
                "user": row["messages"][1]["content"],
                "report": row["messages"][1]["content"],
                "answers": json.loads(row["messages"][2]["content"])["correct_answers"],
            }
        )
    return items


def load_cti_mcq_items() -> list[dict[str, Any]]:
    """CTIBench's multiple-choice questions in this scorer's prompt, each labelled with the site it was drawn from."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    path = hf_hub_download(CTI_BENCH, "cti-mcq.tsv", repo_type="dataset", revision=CTI_BENCH_REVISION)
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))
    items = []
    for index, row in enumerate(rows):
        options = "\n".join(f"{letter}. {row[f'Option {letter}']}" for letter in "ABCD")
        url = row["URL"]
        items.append(
            {
                "index": index,
                "report_id": url.split("/")[2] if url.startswith("http") else "other",
                "user": f"Question: {row['Question']}\nOptions:\n{options}",
                "report": row["Question"],
                "answers": [row["GT"].strip().upper()],
            }
        )
    return items


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--task", choices=[*TASKS, HOLDOUT_TASK, CTI_MCQ_TASK, *CTI_ANALYST_TASKS], required=True)
    parser.add_argument("--items-file", type=Path, default=None, help="defense_holdout.jsonl, for attack_holdout.")
    parser.add_argument("--chat-template", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--max-report-chars", type=int, default=None, help="Cut longer reports here, and say so.")
    parser.add_argument("--questions-revision", default=None)
    parser.add_argument("--reports-revision", default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.task in CTI_ANALYST_TASKS:
        return run_cti_analyst(args)

    revisions = {QUESTIONS[0]: args.questions_revision, REPORTS[0]: args.reports_revision}
    if args.task == HOLDOUT_TASK:
        items = load_holdout_items(args.items_file)[: args.max_items]
    elif args.task == CTI_MCQ_TASK:
        items = load_cti_mcq_items()[: args.max_items]
    else:
        items = load_items(args.task, revisions)[: args.max_items]
    model, tokenizer = generative._load_model_and_tokenizer(args.model, "bfloat16", args.chat_template)  # noqa: SLF001
    started = time.monotonic()
    # Longest reports first, so a batch that does not fit fails at once and batches pad little.
    order = sorted(range(len(items)), key=lambda i: -len(items[i]["report"]))
    replies: dict[int, tuple[str, bool]] = {}
    cut_reports = 0
    for start in range(0, len(order), args.batch_size):
        chunk = [items[i] for i in order[start : start + args.batch_size]]
        prompts = []
        for item in chunk:
            if "user" in item:
                user = item["user"]
            else:
                report = item["report"]
                if args.max_report_chars is not None and len(report) > args.max_report_chars:
                    report, cut_reports = report[: args.max_report_chars], cut_reports + 1
                user = f"Report:\n{report}\n\nQuestion: {item['question']}\nOptions:\n" + "\n".join(item["options"])
            system = CTI_MCQ_SYSTEM_PROMPT if args.task == CTI_MCQ_TASK else SYSTEM_PROMPT
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            prompts.append(generative._render_messages(tokenizer, messages, False, with_tools=False))  # noqa: SLF001
        generated = generative._generate_batch(  # noqa: SLF001
            model, tokenizer, prompts, seed=42, max_new_tokens=48, temperature=0.0
        )
        for item, reply in zip(chunk, generated, strict=True):
            replies[item["index"]] = reply

    per_item = []
    for item in items:
        predicted = parse_letters(replies[item["index"]][0])
        per_item.append(
            {
                "index": item["index"],
                "report_id": item["report_id"],
                "predicted": predicted,
                "reference": item["answers"],
                "correct": predicted == item["answers"],
            }
        )
    report = {
        "benchmark": {HOLDOUT_TASK: "generated held-out questions", CTI_MCQ_TASK: "CTIBench"}.get(
            args.task, "CyberSOCEval"
        ),
        "task": args.task,
        "sources": {CTI_BENCH: CTI_BENCH_REVISION}
        if args.task == CTI_MCQ_TASK
        else {"questions": QUESTIONS[0], "reports": REPORTS[0], "revisions": revisions},
        "model": args.model,
        "items": len(items),
        "correct": sum(row["correct"] for row in per_item),
        "accuracy": round(100 * sum(row["correct"] for row in per_item) / len(items), 2),
        "unparsed": sum(row["predicted"] is None for row in per_item),
        "answers_with_several_letters": sum(len(row["predicted"] or []) > 1 for row in per_item),
        "by_source": {
            source: [sum(r["correct"] for r in per_item if r["report_id"] == source), count]
            for source, count in sorted(Counter(r["report_id"] for r in per_item).items())
        },
        "reports_cut": cut_reports,
        "max_report_chars": args.max_report_chars,
        "decoding": {
            "temperature": 0.0,
            "max_new_tokens": 48,
            "enable_thinking": False,
            "batch_size": args.batch_size,
        },
        "seconds": round(time.monotonic() - started, 1),
        "per_item": per_item,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_item"}, indent=2))  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
