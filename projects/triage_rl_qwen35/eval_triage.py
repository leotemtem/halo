"""Tokenless, multi-turn 3-seed evaluator for Defensive Alert Triage (Qwen3.5-9B & PEFT LoRA).

Runs complete multi-turn read-only tool-calling episodes inside ReplaySession using Qwen3.5's
native chat template and XML tool-call syntax (consistent with vLLM's Qwen3.5 tool parser).
Batches active episodes per turn so 80 held-out cases x 3 seeds completes fast on 1 GPU.

Examples:
  # Local CPU sanity checks (0 GPU):
  python3 projects/triage_rl_qwen35/eval_triage.py --eval-data data/triage_rl_qwen35/env_eval.jsonl --dry-run-gold
  python3 projects/triage_rl_qwen35/eval_triage.py --eval-data data/triage_rl_qwen35/env_eval.jsonl --dry-run-no-tools

  # GPU 3-seed evaluation:
  python3 projects/triage_rl_qwen35/eval_triage.py \
      --model Qwen/Qwen3.5-9B \
      --eval-data data/triage_rl_qwen35/env_eval.jsonl \
      --seeds 42,43,44 \
      --batch-size 8 \
      --out eval_base.json
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from grader import TriageGrade, grade_triage_episode, strip_thinking, summarize_triage_grades  # noqa: E402
from tools import TOOL_SCHEMAS, TRIAGE_SYSTEM_PROMPT, ReplaySession  # noqa: E402


_XML_CALL_RE = re.compile(r"<tool_call>\s*<function=([^>\s]+)\s*>(.*?)</function>\s*</tool_call>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)\s*>(.*?)</parameter>", re.DOTALL)
_JSON_CALL_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def parse_qwen_tool_calls(text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse Qwen3.5 native XML <tool_call><function=...> or JSON <tool_call>{...} blocks."""
    cleaned = strip_thinking(text)
    calls: list[tuple[str, dict[str, Any]]] = []

    for fn_name, body in _XML_CALL_RE.findall(cleaned):
        args: dict[str, Any] = {}
        for p_name, p_val in _XML_PARAM_RE.findall(body):
            raw = p_val.strip()
            try:
                args[p_name.strip()] = json.loads(raw)
            except json.JSONDecodeError:
                args[p_name.strip()] = raw
        calls.append((fn_name.strip(), args))

    if not calls:
        for raw_json in _JSON_CALL_RE.findall(cleaned):
            try:
                obj = json.loads(raw_json)
                if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                    args = obj.get("arguments") or {}
                    if isinstance(args, str):
                        args = json.loads(args)
                    calls.append((obj["name"].strip(), dict(args)))
            except Exception:
                continue

    return calls


def load_eval_episodes(eval_data: str) -> list[dict[str, Any]]:
    path = Path(eval_data)
    if path.exists():
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        from datasets import load_dataset

        rows = [dict(r) for r in load_dataset(eval_data, split="test")]

    parsed: list[dict[str, Any]] = []
    for r in rows:
        ans = json.loads(r["answer"]) if isinstance(r["answer"], str) else dict(r["answer"])
        parsed.append({"prompt": r["prompt"], **ans})
    return parsed


def _load_model_and_tokenizer(model_id: str, dtype_name: str):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    torch_dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}[dtype_name]
    is_peft = (Path(model_id) / "adapter_config.json").exists()
    base_model_id = model_id
    if not is_peft and not Path(model_id).exists():
        try:
            from huggingface_hub import file_exists

            is_peft = bool(file_exists(model_id, "adapter_config.json"))
        except Exception:
            is_peft = False

    if is_peft:
        from peft import PeftConfig

        base_model_id = PeftConfig.from_pretrained(model_id).base_model_name_or_path

    cfg = AutoConfig.from_pretrained(base_model_id)
    if getattr(cfg, "model_type", "") in ("qwen3_5", "qwen3_5_moe"):
        from transformers import AutoModelForImageTextToText

        model_cls = AutoModelForImageTextToText
    else:
        model_cls = AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(model_id if not is_peft else base_model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = model_cls.from_pretrained(base_model_id, dtype=torch_dtype, device_map="auto")
    if is_peft:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, model_id)
    model.eval()
    return model, tokenizer


def _render_messages(tokenizer: Any, messages: list[dict[str, Any]], enable_thinking: bool) -> str:
    kwargs: dict[str, Any] = {
        "tools": TOOL_SCHEMAS,
        "tokenize": False,
        "add_generation_prompt": True,
    }
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=enable_thinking, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def _generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    *,
    seed: int,
    max_new_tokens: int,
    temperature: float,
) -> list[str]:
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    inputs = tokenizer(prompts, return_tensors="pt", padding=True)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    prompt_len = inputs["input_ids"].shape[1]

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
        out_ids = model.generate(**inputs, **gen_kwargs)
    return [tokenizer.decode(row[prompt_len:], skip_special_tokens=True) for row in out_ids]


def _run_dry_seed(episodes: list[dict[str, Any]], mode: str) -> list[TriageGrade]:
    grades: list[TriageGrade] = []
    for ep in episodes:
        ref = ep["reference"]
        sess = ReplaySession(snapshot={"telemetry": ep["telemetry"]}, max_calls=6)
        if mode == "gold":
            for tn, ta in ref["recommended_tools"]:
                sess.call_tool(tn, ta)
            eids = next(s for s in ref["sufficient_evidence_sets"] if set(s).issubset(sess.retrieved_evidence_ids))
            final_text = json.dumps(
                {
                    "disposition": ref["disposition"],
                    "risk_score": ref["risk_score"],
                    "evidence_ids": eids,
                    "rationale": ref["gold_rationale"],
                }
            )
        else:
            # Zero tool calls, naive escalate-everything baseline (like OpenSec's high-FP baseline)
            final_text = json.dumps(
                {
                    "disposition": "escalate",
                    "risk_score": 80,
                    "evidence_ids": [],
                    "rationale": "Suspicious sign-in alert flagged; escalating without tool calls.",
                }
            )
        grades.append(
            grade_triage_episode(
                case_id=ep["id"],
                scenario_family=ep["scenario_family"],
                reference=ref,
                final_response=final_text,
                retrieved_evidence_ids=sess.retrieved_evidence_ids,
                tool_calls=len(sess.call_history),
                duplicate_calls=sess.duplicate_calls,
                invalid_calls=sess.invalid_calls,
            )
        )
    return grades


def _run_model_seed(
    model: Any,
    tokenizer: Any,
    episodes: list[dict[str, Any]],
    *,
    seed: int,
    max_turns: int,
    max_calls: int,
    batch_size: int,
    max_new_tokens: int,
    temperature: float,
    enable_thinking: bool,
) -> list[TriageGrade]:
    states = [
        {
            "ep": ep,
            "sess": ReplaySession(snapshot={"telemetry": ep["telemetry"]}, max_calls=max_calls),
            "messages": [
                {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
                {"role": "user", "content": ep["prompt"]},
            ],
            "done": False,
            "final_response": "",
        }
        for ep in episodes
    ]

    for turn in range(max_turns):
        active = [st for st in states if not st["done"]]
        if not active:
            break

        for start in range(0, len(active), max(1, batch_size)):
            chunk = active[start : start + max(1, batch_size)]
            rendered = [_render_messages(tokenizer, st["messages"], enable_thinking) for st in chunk]
            replies = _generate_batch(
                model,
                tokenizer,
                rendered,
                seed=seed + turn * 1000 + start,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            for st, reply in zip(chunk, replies, strict=True):
                calls = parse_qwen_tool_calls(reply)
                if calls and turn < max_turns - 1:
                    tool_call_objs = []
                    tool_msgs = []
                    for c_idx, (fn_name, fn_args) in enumerate(calls[:2]):
                        cid = f"t{turn}_{c_idx}"
                        tool_call_objs.append({"id": cid, "type": "function", "function": {"name": fn_name, "arguments": fn_args}})
                        obs = st["sess"].call_tool(fn_name, fn_args)
                        tool_msgs.append({"role": "tool", "tool_call_id": cid, "name": fn_name, "content": obs})
                    st["messages"].append({"role": "assistant", "content": "", "tool_calls": tool_call_objs})
                    st["messages"].extend(tool_msgs)
                else:
                    st["done"] = True
                    st["final_response"] = reply

    grades: list[TriageGrade] = []
    for st in states:
        ep = st["ep"]
        sess = st["sess"]
        grades.append(
            grade_triage_episode(
                case_id=ep["id"],
                scenario_family=ep["scenario_family"],
                reference=ep["reference"],
                final_response=st["final_response"],
                retrieved_evidence_ids=sess.retrieved_evidence_ids,
                tool_calls=len(sess.call_history),
                duplicate_calls=sess.duplicate_calls,
                invalid_calls=sess.invalid_calls,
                truncated=not st["done"],
            )
        )
    return grades


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate multi-turn defensive alert triage across 3 seeds.")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--eval-data", type=str, default="data/triage_rl_qwen35/env_eval.jsonl")
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--max-calls", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--dry-run-gold", action="store_true")
    parser.add_argument("--dry-run-no-tools", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.monotonic()
    episodes = load_eval_episodes(args.eval_data)
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    model = tokenizer = None
    if not (args.dry_run_gold or args.dry_run_no_tools):
        if not args.model:
            parser.error("--model is required unless --dry-run-gold or --dry-run-no-tools is set.")
        model, tokenizer = _load_model_and_tokenizer(args.model, args.dtype)

    per_seed: list[dict[str, Any]] = []
    for seed in seeds:
        if args.dry_run_gold:
            grades = _run_dry_seed(episodes, "gold")
        elif args.dry_run_no_tools:
            grades = _run_dry_seed(episodes, "no_tools")
        else:
            grades = _run_model_seed(
                model,
                tokenizer,
                episodes,
                seed=seed,
                max_turns=args.max_turns,
                max_calls=args.max_calls,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                enable_thinking=args.enable_thinking,
            )
        per_seed.append({"seed": seed, **summarize_triage_grades(grades)})

    def _agg(key: str) -> tuple[float, float]:
        vals = [r[key] for r in per_seed]
        return round(statistics.mean(vals), 2), (round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0)

    ev_mean, ev_std = _agg("evidence_verified_score")
    rec_mean, rec_std = _agg("verified_incident_recall")
    rec50_mean, rec50_std = _agg("recall_at_50pct_workload")
    wk_mean, wk_std = _agg("analyst_workload_rate")

    report = {
        "model": args.model or ("dry-run-gold" if args.dry_run_gold else "dry-run-no-tools"),
        "eval_data": args.eval_data,
        "seeds": seeds,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "headline_evidence_verified_mean": ev_mean,
        "headline_evidence_verified_std": ev_std,
        "verified_incident_recall_mean": rec_mean,
        "verified_incident_recall_std": rec_std,
        "recall_at_50pct_workload_mean": rec50_mean,
        "recall_at_50pct_workload_std": rec50_std,
        "analyst_workload_mean": wk_mean,
        "analyst_workload_std": wk_std,
        "per_seed": per_seed,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
