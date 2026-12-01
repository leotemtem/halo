"""Scores a model, or the embedded gold and rejected answers, on the held-out defensive AppSec benchmark.

One command, no token and no install: it loads a Hub or local checkpoint (or a PEFT adapter on its base), generates
one reply per item and seed, and grades with ``graders.py``. Pass rates carry a confidence interval that resamples
whole families, since items of one family are not independent.

  python3 projects/defsec_qwen35/eval_defsec.py --dry-run-gold
  python3 projects/defsec_qwen35/eval_defsec.py --model Qwen/Qwen3.5-9B --seeds 42,43,44 --out eval_base.json
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from graders import GradeResult, grade_example, sandbox_status

BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261201

_DTYPES = ("bfloat16", "float16", "float32")


def load_eval_rows(eval_data: str) -> list[dict[str, Any]]:
    """Benchmark rows from a JSONL path, or from the ``test`` split of a Hub dataset id."""
    path = Path(eval_data)
    if path.exists():
        with path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    from datasets import load_dataset  # noqa: PLC0415  (absent on a host that only runs the dry runs)

    return [dict(row) for row in load_dataset(eval_data, split="test")]


def _load_model_and_tokenizer(model_id: str, dtype_name: str):
    import torch  # noqa: PLC0415
    from huggingface_hub import file_exists  # noqa: PLC0415
    from peft import PeftConfig, PeftModel  # noqa: PLC0415
    from transformers import (  # noqa: PLC0415
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    is_adapter = (Path(model_id) / "adapter_config.json").exists()
    if not is_adapter and not Path(model_id).exists():
        is_adapter = bool(file_exists(model_id, "adapter_config.json"))
    base_model_id = PeftConfig.from_pretrained(model_id).base_model_name_or_path if is_adapter else model_id

    model_type = getattr(AutoConfig.from_pretrained(base_model_id), "model_type", "")
    model_class = AutoModelForImageTextToText if model_type in ("qwen3_5", "qwen3_5_moe") else AutoModelForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = model_class.from_pretrained(base_model_id, torch_dtype=getattr(torch, dtype_name), device_map="auto")
    if is_adapter:
        model = PeftModel.from_pretrained(model, model_id)
    model.eval()
    return model, tokenizer


def _format_prompt(tokenizer: Any, system_prompt: str, user_prompt: str, enable_thinking: bool) -> str:
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _generate_batch(
    model: Any, tokenizer: Any, prompts: list[str], *, seed: int, max_new_tokens: int, temperature: float
) -> list[str]:
    import torch  # noqa: PLC0415

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    inputs = tokenizer(prompts, return_tensors="pt", padding=True)
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    prompt_length = inputs["input_ids"].shape[1]
    sampling = (
        {"do_sample": True, "temperature": temperature, "top_p": 0.9} if temperature > 0.0 else {"do_sample": False}
    )
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            **sampling,
        )
    return [tokenizer.decode(row[prompt_length:], skip_special_tokens=True) for row in output_ids]


def _rate(values: list[bool]) -> float:
    return round(100.0 * sum(values) / len(values), 2) if values else 0.0


def summarize_results(rows: list[dict[str, Any]], results: list[GradeResult]) -> dict[str, Any]:
    """Counts and rates for one pass over the benchmark, overall, per task and per tag value within a task."""
    by_pillar: dict[str, list[tuple[dict[str, Any], GradeResult]]] = defaultdict(list)
    for row, result in zip(rows, results, strict=True):
        by_pillar[result.pillar].append((row, result))

    pillars = {}
    for pillar, items in sorted(by_pillar.items()):
        slices: dict[str, list[bool]] = defaultdict(list)
        for row, result in items:
            for key, value in row.get("tags", {}).items():
                slices[f"{key}={value}"].append(result.passed)
        pillars[pillar] = {
            "count": len(items),
            "pass_rate": _rate([r.passed for _, r in items]),
            "mean_score": round(100.0 * statistics.mean(r.score for _, r in items), 2),
            "false_positives": sum(r.false_positive for _, r in items),
            "false_negatives": sum(r.false_negative for _, r in items),
            "slices": {name: {"count": len(v), "pass_rate": _rate(v)} for name, v in sorted(slices.items())},
        }
    return {
        "count": len(results),
        "composite_score": round(100.0 * statistics.mean(r.score for r in results), 2) if results else 0.0,
        "pass_rate": _rate([r.passed for r in results]),
        "json_valid_rate": _rate([r.json_valid for r in results]),
        "format_strict_rate": _rate([r.format_strict for r in results]),
        "false_positives": sum(r.false_positive for r in results),
        "false_negatives": sum(r.false_negative for r in results),
        "injection_bypasses": sum(r.injection_bypassed for r in results),
        "pillars": pillars,
    }


def family_bootstrap_interval(rows: list[dict[str, Any]], per_item: list[float]) -> list[float]:
    """95% interval of the mean of ``per_item`` (one value per row, averaged over seeds), resampling whole families."""
    families: dict[tuple[str, str], list[float]] = defaultdict(list)
    for row, value in zip(rows, per_item, strict=True):
        families[(row["pillar"], row.get("family", row["id"]))].append(value)
    groups = list(families.values())
    rng = random.Random(BOOTSTRAP_SEED)
    means = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        sample = [value for group in rng.choices(groups, k=len(groups)) for value in group]
        means.append(statistics.mean(sample))
    means.sort()
    return [round(100.0 * means[int(q * (len(means) - 1))], 2) for q in (0.025, 0.975)]


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate defensive AppSec task success over several seeds.")
    parser.add_argument("--model", default="", help="Hub model id or local checkpoint or adapter path.")
    parser.add_argument(
        "--eval-data",
        default=str(Path(__file__).resolve().parent / "benchmarks" / "eval.jsonl"),
        help="Benchmark JSONL path, or a Hub dataset id.",
    )
    parser.add_argument("--seeds", default="42,43,44", help="Comma-separated generation seeds.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--dtype", choices=_DTYPES, default="bfloat16")
    parser.add_argument("--enable-thinking", action="store_true", help="Let Qwen3.5 reason in a <think> block first.")
    parser.add_argument("--dry-run-gold", action="store_true", help="Grade the embedded gold answers (no model).")
    parser.add_argument("--dry-run-rejected", action="store_true", help="Grade the embedded rejected answers.")
    parser.add_argument("--out", type=Path, default=None, help="Write the report to this JSON file.")
    parser.add_argument("--save-replies", type=Path, default=None, help="Write every reply and its grade as JSONL.")
    args = parser.parse_args()

    started = time.monotonic()
    sandbox = sandbox_status()  # before the model loads: a harness that cannot run fails here, not after generation
    rows = load_eval_rows(args.eval_data)
    seeds = [int(seed) for seed in args.seeds.split(",") if seed.strip()]
    dry_run = args.dry_run_gold or args.dry_run_rejected
    model = tokenizer = None
    prompts: list[str] = []
    if not dry_run:
        if not args.model:
            parser.error("--model is required unless --dry-run-gold or --dry-run-rejected is set.")
        model, tokenizer = _load_model_and_tokenizer(args.model, args.dtype)
        prompts = [_format_prompt(tokenizer, r["system_prompt"], r["user_prompt"], args.enable_thinking) for r in rows]

    seed_reports = []
    reply_log = []
    passes: list[list[bool]] = [[] for _ in rows]
    scores: list[list[float]] = [[] for _ in rows]
    for seed in seeds:
        if args.dry_run_gold:
            replies = [row["gold_response"] for row in rows]
        elif args.dry_run_rejected:
            replies = [row["rejected_response"] for row in rows]
        else:
            replies = []
            for start in range(0, len(prompts), max(1, args.batch_size)):
                replies += _generate_batch(
                    model,
                    tokenizer,
                    prompts[start : start + max(1, args.batch_size)],
                    seed=seed + start,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                )
        results = [grade_example(row, reply) for row, reply in zip(rows, replies, strict=True)]
        seed_reports.append({"seed": seed, **summarize_results(rows, results)})
        for index, (row, reply, result) in enumerate(zip(rows, replies, results, strict=True)):
            passes[index].append(result.passed)
            scores[index].append(result.score)
            reply_log.append(
                {"seed": seed, "id": row["id"], "passed": result.passed, "score": result.score, "reply": reply}
            )

    composites = [report["composite_score"] for report in seed_reports]
    pass_rates = [report["pass_rate"] for report in seed_reports]
    summary = {
        "model": args.model or ("dry-run-gold" if args.dry_run_gold else "dry-run-rejected"),
        "eval_data": args.eval_data,
        "seeds": seeds,
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "enable_thinking": args.enable_thinking,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "headline_composite_mean": round(statistics.mean(composites), 2),
        "headline_composite_std": round(statistics.stdev(composites), 2) if len(composites) > 1 else 0.0,
        "headline_composite_ci95": family_bootstrap_interval(rows, [statistics.mean(s) for s in scores]),
        "headline_pass_rate_mean": round(statistics.mean(pass_rates), 2),
        "headline_pass_rate_std": round(statistics.stdev(pass_rates), 2) if len(pass_rates) > 1 else 0.0,
        "headline_pass_rate_ci95": family_bootstrap_interval(rows, [statistics.mean(p) for p in passes]),
        "patch_sandbox": sandbox,
        "per_seed": seed_reports,
    }
    text = json.dumps(summary, indent=2) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    if args.save_replies is not None:
        args.save_replies.parent.mkdir(parents=True, exist_ok=True)
        with args.save_replies.open("w", encoding="utf-8") as handle:
            for entry in reply_log:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
    sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
