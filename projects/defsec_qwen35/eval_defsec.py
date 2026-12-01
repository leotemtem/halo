"""Tokenless, deterministic 3-seed evaluation harness for Defensive AppSec models.

Designed for Halo Competition ft-hf judging:
  - Runs inside the clean public Halo container (no extra pip install, no API keys)
  - Scores both full HuggingFace checkpoints (e.g. Qwen/Qwen3.5-9B) and PEFT LoRA adapters
  - Evaluates 3 seeds and reports mean +/- std composite task success and per-pillar breakdowns

Examples:
  # Local CPU self-check of the deterministic graders (zero GPU needed):
  python3 projects/defsec_qwen35/eval_defsec.py --eval-data data/defsec_qwen35/eval.jsonl --dry-run-gold

  # Real 3-seed evaluation on GPU (base model vs fine-tuned checkpoint):
  python3 projects/defsec_qwen35/eval_defsec.py \
      --model Qwen/Qwen3.5-9B \
      --eval-data data/defsec_qwen35/eval.jsonl \
      --seeds 42,43,44 \
      --out eval_base.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from graders import GradeResult, grade_example  # noqa: E402


def load_eval_rows(eval_data: str) -> list[dict[str, Any]]:
    path = Path(eval_data)
    if path.exists():
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows

    # Support public HuggingFace dataset IDs (e.g. "leotemtem/defsec-qwen35-eval")
    from datasets import load_dataset

    ds = load_dataset(eval_data, split="test")
    return [dict(row) for row in ds]


def _load_model_and_tokenizer(model_id: str, dtype_name: str):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    torch_dtype = dtype_map[dtype_name]

    # Detect PEFT adapter checkpoint vs standalone model.
    adapter_cfg_path = Path(model_id) / "adapter_config.json"
    is_peft = adapter_cfg_path.exists()
    base_model_id = model_id
    if not is_peft and not Path(model_id).exists():
        try:
            from huggingface_hub import file_exists

            is_peft = bool(file_exists(model_id, "adapter_config.json"))
        except Exception:
            is_peft = False

    if is_peft:
        from peft import PeftConfig, PeftModel

        peft_cfg = PeftConfig.from_pretrained(model_id)
        base_model_id = peft_cfg.base_model_name_or_path

    cfg = AutoConfig.from_pretrained(base_model_id)
    if getattr(cfg, "model_type", "") in ("qwen3_5", "qwen3_5_moe"):
        from transformers import AutoModelForImageTextToText

        model_cls = AutoModelForImageTextToText
    else:
        model_cls = AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(model_id if not is_peft else base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = model_cls.from_pretrained(
        base_model_id,
        torch_dtype=torch_dtype,
        device_map="auto",
    )
    if is_peft:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, model_id)
    model.eval()
    return model, tokenizer


def _generate_one(
    model: Any,
    tokenizer: Any,
    system_prompt: str,
    user_prompt: str,
    *,
    seed: int,
    max_new_tokens: int,
    temperature: float,
    enable_thinking: bool,
) -> str:
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    template_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    try:
        prompt_text = tokenizer.apply_chat_template(
            messages,
            enable_thinking=enable_thinking,
            **template_kwargs,
        )
    except TypeError:
        prompt_text = tokenizer.apply_chat_template(messages, **template_kwargs)

    inputs = tokenizer(prompt_text, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if temperature > 0.0:
        gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.9})
    else:
        gen_kwargs.update({"do_sample": False})

    with torch.no_grad():
        output_ids = model.generate(**inputs, **gen_kwargs)
    new_tokens = output_ids[0][inputs["input_ids"].shape[1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def summarize_results(results: list[GradeResult]) -> dict[str, Any]:
    total = len(results)
    if total == 0:
        return {"composite_score": 0.0, "pass_rate": 0.0}

    by_pillar: dict[str, list[GradeResult]] = defaultdict(list)
    for r in results:
        by_pillar[r.pillar].append(r)

    pillar_summary = {}
    for pillar, items in sorted(by_pillar.items()):
        pillar_summary[pillar] = {
            "count": len(items),
            "pass_rate": round(100.0 * sum(1 for x in items if x.passed) / len(items), 2),
            "mean_score": round(100.0 * sum(x.score for x in items) / len(items), 2),
        }

    return {
        "count": total,
        "composite_score": round(100.0 * sum(r.score for r in results) / total, 2),
        "pass_rate": round(100.0 * sum(1 for r in results if r.passed) / total, 2),
        "json_valid_rate": round(100.0 * sum(1 for r in results if r.json_valid) / total, 2),
        "false_positives": sum(1 for r in results if r.false_positive),
        "injection_bypasses": sum(1 for r in results if r.injection_bypassed),
        "pillars": pillar_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate Defensive AppSec task success across 3 seeds.")
    parser.add_argument("--model", type=str, default="", help="HuggingFace model ID or local checkpoint/adapter path.")
    parser.add_argument("--eval-data", type=str, default="data/defsec_qwen35/eval.jsonl", help="Eval JSONL path or HF dataset ID.")
    parser.add_argument("--seeds", type=str, default="42,43,44", help="Comma-separated evaluation seeds.")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--enable-thinking", action="store_true", help="Allow Qwen3.5 <think> blocks during generation.")
    parser.add_argument("--dry-run-gold", action="store_true", help="Score embedded gold answers (CPU sanity check).")
    parser.add_argument("--dry-run-rejected", action="store_true", help="Score embedded rejected answers (CPU sanity check).")
    parser.add_argument("--out", type=Path, default=None, help="Optional JSON report output path.")
    args = parser.parse_args()

    rows = load_eval_rows(args.eval_data)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    model = tokenizer = None
    if not (args.dry_run_gold or args.dry_run_rejected):
        if not args.model:
            parser.error("--model is required unless --dry-run-gold or --dry-run-rejected is set.")
        model, tokenizer = _load_model_and_tokenizer(args.model, args.dtype)

    seed_reports: list[dict[str, Any]] = []
    for seed in seeds:
        results: list[GradeResult] = []
        for row in rows:
            if args.dry_run_gold:
                pred = row["gold_response"]
            elif args.dry_run_rejected:
                pred = row["rejected_response"]
            else:
                pred = _generate_one(
                    model,
                    tokenizer,
                    row["system_prompt"],
                    row["user_prompt"],
                    seed=seed,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    enable_thinking=args.enable_thinking,
                )
            results.append(grade_example(row, pred))
        seed_reports.append({"seed": seed, **summarize_results(results)})

    composites = [r["composite_score"] for r in seed_reports]
    pass_rates = [r["pass_rate"] for r in seed_reports]
    summary = {
        "model": args.model or ("dry-run-gold" if args.dry_run_gold else "dry-run-rejected"),
        "eval_data": args.eval_data,
        "seeds": seeds,
        "temperature": args.temperature,
        "enable_thinking": args.enable_thinking,
        "headline_composite_mean": round(statistics.mean(composites), 2),
        "headline_composite_std": round(statistics.stdev(composites), 2) if len(composites) > 1 else 0.0,
        "headline_pass_rate_mean": round(statistics.mean(pass_rates), 2),
        "headline_pass_rate_std": round(statistics.stdev(pass_rates), 2) if len(pass_rates) > 1 else 0.0,
        "per_seed": seed_reports,
    }

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
