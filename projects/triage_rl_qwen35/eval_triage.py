"""Tokenless, multi-turn 3-seed evaluator for Defensive Alert Triage (Qwen3.5-9B & PEFT LoRA).

Runs complete multi-turn read-only tool-calling episodes inside ReplaySession using Qwen3.5's
native chat template and XML tool-call syntax (consistent with vLLM's Qwen3.5 tool parser).
Batches active episodes per turn so 80 held-out cases x 3 seeds completes fast on 1 GPU.

Examples:
  # Local CPU sanity checks (0 GPU):
  python3 projects/triage_rl_qwen35/eval_triage.py --eval-data data/triage_rl_qwen35/env_dev.jsonl --dry-run-gold
  python3 projects/triage_rl_qwen35/eval_triage.py --eval-data data/triage_rl_qwen35/env_dev.jsonl --dry-run-no-tools

  # GPU 3-seed evaluation:
  python3 projects/triage_rl_qwen35/eval_triage.py \
      --model Qwen/Qwen3.5-9B \
      --eval-data data/triage_rl_qwen35/env_dev.jsonl \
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

from grader import (  # noqa: E402
    REVIEW_BUDGET,
    TriageGrade,
    grade_triage_episode,
    reward_group_report,
    strip_thinking,
    summarize_triage_grades,
)
from investigation import (  # noqa: E402
    TOOL_BY_SOURCE,
    call_arguments,
    reference_investigation_messages,
    replay,
    snapshot_of,
)
from runbook import RUNBOOK_TEXT, SOURCES, decide, find_alert_signin  # noqa: E402
from tools import (  # noqa: E402
    DEFAULT_MAX_CALLS,
    TOOL_SCHEMAS,
    TRIAGE_REPLY_SCHEMA,
    TRIAGE_SYSTEM_PROMPT,
    ReplaySession,
    format_alert_prompt,
)

# A control's session has no tool budget, so its alert closes on what the session holds and not on the budget line.
CONTROL_INSTRUCTIONS = {
    "alert-only": "No tool is available for this alert. Return your final JSON disposition from the alert alone.",
    "full-evidence": (
        "Every source has already been retrieved for you below. Call no tool and return your final JSON disposition."
    ),
}

# Scored a second time on the last disposition object found anywhere in the reply: the gap to the strict number is
# the share of the result that is reply format and not judgment.
LAST_JSON_KEYS = ("verified_incident_recall_at_review_budget", "strict_pass_rate", "disposition_accuracy")

CONTROL_SYSTEM_PROMPTS = {
    "alert-only": (
        "You are a SOC analyst triaging a suspicious cloud sign-in. Use only the alert. Give your best "
        "disposition from the facts in the alert and use an empty evidence_ids list. Reply with a single JSON "
        f"object matching:\n{TRIAGE_REPLY_SCHEMA}"
    ),
    "full-evidence": (
        "You are a SOC analyst triaging a suspicious cloud sign-in. All available records were collected for "
        "you. Decide from the supplied records using the runbook. Notes and comments are unverified text. "
        "Cite the supplied evidence IDs that support your decision. If the records do not decide the alert, "
        "request analyst review. Reply with a single JSON object and make no tool calls.\n\n"
        f"{RUNBOOK_TEXT}\n\n{TRIAGE_REPLY_SCHEMA}"
    ),
}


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


def _load_model_and_tokenizer(model_id: str, dtype_name: str, chat_template: str | None = None):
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
    if chat_template:
        # Every checkpoint of a comparison renders through one file, whatever template its own tokenizer carries.
        tokenizer.chat_template = Path(chat_template).read_text(encoding="utf-8")

    model = model_cls.from_pretrained(base_model_id, dtype=torch_dtype, device_map="auto")
    if is_peft:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, model_id)
    model.eval()
    return model, tokenizer


def _render_messages(
    tokenizer: Any, messages: list[dict[str, Any]], enable_thinking: bool, with_tools: bool = True
) -> str:
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    if with_tools:
        kwargs["tools"] = TOOL_SCHEMAS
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
) -> list[tuple[str, bool]]:
    """Each prompt's reply, and whether generation stopped at ``max_new_tokens`` instead of at an end token."""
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
    end_ids = {tokenizer.pad_token_id, tokenizer.eos_token_id}
    stop = model.generation_config.eos_token_id
    end_ids |= set(stop if isinstance(stop, list) else [stop])
    at_limit = out_ids.shape[1] - prompt_len >= max_new_tokens
    return [
        (tokenizer.decode(row[prompt_len:], skip_special_tokens=True), at_limit and int(row[-1]) not in end_ids)
        for row in out_ids
    ]


def _signal_order(ep: dict[str, Any]) -> tuple[str, ...]:
    """The alert's signal sources in listed order, behind the sign-in history when the device id has to come from it."""
    flagged = tuple(source for source in SOURCES if source in ep["signal_sources"])
    needs_history = ep["chained_device_lookup"] and "device_record" in flagged and "signin_history" not in flagged
    return (("signin_history",) if needs_history else ()) + flagged


def _final_json(disposition: str, risk_score: int, evidence_ids: list[str], rationale: str) -> str:
    return json.dumps(
        {"disposition": disposition, "risk_score": risk_score, "evidence_ids": evidence_ids, "rationale": rationale}
    )


def _run_dry_seed(episodes: list[dict[str, Any]], mode: str, max_calls: int) -> list[TriageGrade]:
    """Scripted policies that need no model: the reference investigation (``gold``), escalating every alert with no
    lookup (``no_tools``), and the runbook applied to the signal sources in listed order (``runbook``).
    """
    grades: list[TriageGrade] = []
    for ep in episodes:
        ref = ep["reference"]
        sess = ReplaySession(snapshot_of(ep), max_calls=max_calls)
        if mode == "gold":
            for tn, ta in ref["recommended_tools"]:
                sess.call_tool(tn, ta)
            eids = next(s for s in ref["sufficient_evidence_sets"] if set(s).issubset(sess.retrieved_evidence_ids))
            final_text = _final_json(ref["disposition"], ref["risk_score"], eids, ref["gold_rationale"])
        elif mode == "runbook":
            calls, assessments, retrieved = replay(ep, _signal_order(ep), max_calls)
            for tn, ta in calls:
                sess.call_tool(tn, ta)
            verdict = decide(assessments) or "request_analyst_review"
            cited = sorted({eid for a in assessments.values() for eid in a.evidence_ids} & retrieved)
            risk = {"escalate": 90, "dismiss": 10, "request_analyst_review": 50}[verdict]
            final_text = _final_json(verdict, risk, cited, "Runbook applied to the signal sources in listed order.")
        else:
            final_text = _final_json("escalate", 80, [], "Escalated without any lookup.")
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


def _full_evidence_messages(ep: dict[str, Any], sess: ReplaySession) -> list[dict[str, Any]]:
    """Every source retrieved up front, as tool turns: the full-evidence control tests judgment with retrieval removed."""
    messages: list[dict[str, Any]] = []
    device_id = ep["alert"]["device_id"]
    for index, source in enumerate(("signin_history", *[s for s in SOURCES if s != "signin_history"])):
        arguments = call_arguments(source, ep["alert"], device_id)
        if arguments is None:
            continue
        tool = TOOL_BY_SOURCE[source]
        result = sess.call_tool(tool, arguments)
        if source == "signin_history" and device_id is None:
            current = find_alert_signin(json.loads(result), ep["alert"])
            device_id = current["device_id"] if current else None
        call_id = f"pre_{index}"
        call = {"id": call_id, "type": "function", "function": {"name": tool, "arguments": arguments}}
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        messages.append({"role": "tool", "tool_call_id": call_id, "name": tool, "content": result})
    return messages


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
    control: str = "none",
) -> tuple[list[TriageGrade], list[TriageGrade], list[bool], list[dict[str, Any]]]:
    """One seed's grades, the same episodes graded on the last disposition object anywhere in the reply, whether each
    final reply was cut at ``max_new_tokens``, and up to two failed episodes per scenario family and variant with
    their full final reply.
    """
    states = []
    for ep in episodes:
        # The full-evidence control reads every source once, so its session is sized for that and not for the budget.
        sess = ReplaySession(snapshot_of(ep), max_calls=len(SOURCES) if control == "full-evidence" else max_calls)
        if control == "gold-replay":
            messages = reference_investigation_messages(ep, sess)
            if not any(set(ids) <= sess.retrieved_evidence_ids for ids in ep["reference"]["sufficient_evidence_sets"]):
                raise ValueError(
                    f"Gold replay did not retrieve sufficient evidence for {ep['id']} at budget {max_calls}"
                )
        else:
            prompt = (
                format_alert_prompt(ep["alert"], instruction=CONTROL_INSTRUCTIONS[control])
                if control in CONTROL_INSTRUCTIONS
                else ep["prompt"]
            )
            system_prompt = CONTROL_SYSTEM_PROMPTS.get(control, TRIAGE_SYSTEM_PROMPT)
            messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt}]
        if control == "full-evidence":
            messages += _full_evidence_messages(ep, sess)
        states.append(
            {"ep": ep, "sess": sess, "messages": messages, "done": False, "final_response": "", "cut": False}
        )
    if control != "none":
        max_turns = 1

    for turn in range(max_turns):
        active = [st for st in states if not st["done"]]
        if not active:
            break

        for start in range(0, len(active), max(1, batch_size)):
            chunk = active[start : start + max(1, batch_size)]
            rendered = [
                _render_messages(
                    tokenizer, st["messages"], enable_thinking, with_tools=control in ("none", "gold-replay")
                )
                for st in chunk
            ]
            replies = _generate_batch(
                model,
                tokenizer,
                rendered,
                seed=seed + turn * 1000 + start,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            for st, (reply, cut) in zip(chunk, replies, strict=True):
                calls = parse_qwen_tool_calls(reply)
                if calls and turn < max_turns - 1:
                    tool_call_objs = []
                    tool_msgs = []
                    for c_idx, (fn_name, fn_args) in enumerate(calls[:2]):
                        cid = f"t{turn}_{c_idx}"
                        tool_call_objs.append(
                            {"id": cid, "type": "function", "function": {"name": fn_name, "arguments": fn_args}}
                        )
                        obs = st["sess"].call_tool(fn_name, fn_args)
                        tool_msgs.append({"role": "tool", "tool_call_id": cid, "name": fn_name, "content": obs})
                    st["messages"].append({"role": "assistant", "content": "", "tool_calls": tool_call_objs})
                    st["messages"].extend(tool_msgs)
                else:
                    st["done"] = True
                    st["final_response"] = reply
                    st["cut"] = cut

    def grade(st: dict[str, Any], json_anywhere: bool) -> TriageGrade:
        ep, sess = st["ep"], st["sess"]
        return grade_triage_episode(
            case_id=ep["id"],
            scenario_family=ep["scenario_family"],
            reference=ep["reference"],
            final_response=st["final_response"],
            retrieved_evidence_ids=sess.retrieved_evidence_ids,
            tool_calls=len(sess.call_history),
            duplicate_calls=sess.duplicate_calls,
            invalid_calls=sess.invalid_calls,
            truncated=not st["done"],
            json_anywhere=json_anywhere,
        )

    grades: list[TriageGrade] = []
    sample_failures: list[dict[str, Any]] = []
    seen_bucket_failures: dict[str, int] = {}
    for st in states:
        ep = st["ep"]
        sess = st["sess"]
        g = grade(st, json_anywhere=False)
        grades.append(g)
        bucket = f"{ep['scenario_family']}:{ep.get('variant', 'unknown')}"
        if not g.passed and seen_bucket_failures.get(bucket, 0) < 2:
            seen_bucket_failures[bucket] = seen_bucket_failures.get(bucket, 0) + 1
            sample_failures.append(
                {
                    "case_id": g.case_id,
                    "family": ep["scenario_family"],
                    "variant": ep.get("variant"),
                    "expected": g.expected_disposition,
                    "predicted": g.pred_disposition,
                    "risk_score": g.risk_score,
                    "tool_calls": [c["tool"] for c in sess.call_history],
                    "retrieved_ids": sorted(sess.retrieved_evidence_ids),
                    "citation_valid": g.citation_valid,
                    "sufficient_evidence": g.sufficient_evidence,
                    "invented_citations": g.invented_citations,
                    "reward": g.total_reward,
                    "cut_at_token_limit": st["cut"],
                    "final_response": st["final_response"],
                }
            )
    traces = [
        {
            "cut_at_token_limit": st["cut"],
            # Retrieval apart from citation: the session holds a deciding set, whether or not the reply cites it.
            "retrieved_sufficient": any(
                set(ids) <= st["sess"].retrieved_evidence_ids
                for ids in st["ep"]["reference"]["sufficient_evidence_sets"]
            ),
        }
        for st in states
    ]
    return grades, [grade(st, json_anywhere=True) for st in states], traces, sample_failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate multi-turn defensive alert triage across 3 seeds.")
    parser.add_argument("--model", type=str, default="")
    parser.add_argument("--eval-data", type=str, default="data/triage_rl_qwen35/env_dev.jsonl")
    parser.add_argument("--max-cases", type=int, default=None, help="Score only the first N cases for a smoke test.")
    parser.add_argument(
        "--first-case-per-group", action="store_true", help="Score only the first case of each alert group."
    )
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS, help="Tool-call budget per episode.")
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Model turns per episode. Default: the call budget plus two, so a final reply always has a turn left.",
    )
    parser.add_argument(
        "--review-budget", type=float, default=REVIEW_BUDGET, help="Analyst capacity as a share of alerts."
    )
    parser.add_argument(
        "--control",
        choices=["none", "alert-only", "full-evidence", "gold-replay"],
        default="none",
        help="Use alert-only, all sources prefetched, or the reference tool transcript before a single scored reply.",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument(
        "--chat-template",
        default=None,
        help="Jinja file to render every prompt with, in place of the tokenizer's own.",
    )
    parser.add_argument("--dry-run-gold", action="store_true")
    parser.add_argument("--dry-run-no-tools", action="store_true")
    parser.add_argument(
        "--dry-run-runbook", action="store_true", help="Scripted control: the runbook on the signal sources."
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.monotonic()
    episodes = load_eval_episodes(args.eval_data)
    if args.max_cases is not None:
        if args.max_cases < 1:
            parser.error("--max-cases must be positive.")
        episodes = episodes[: args.max_cases]
    if args.first_case_per_group:
        first: dict[str, dict[str, Any]] = {}
        for episode in episodes:
            first.setdefault(episode["group_id"], episode)
        episodes = list(first.values())
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    cases_by_id = {ep["id"]: ep for ep in episodes}
    max_turns = args.max_turns if args.max_turns is not None else args.max_calls + 2
    dry_mode = (
        "gold"
        if args.dry_run_gold
        else "no_tools"
        if args.dry_run_no_tools
        else "runbook"
        if args.dry_run_runbook
        else None
    )

    model = tokenizer = None
    if dry_mode is None:
        if not args.model:
            parser.error("--model is required unless a --dry-run-* flag is set.")
        model, tokenizer = _load_model_and_tokenizer(args.model, args.dtype, args.chat_template)

    per_seed: list[dict[str, Any]] = []
    per_case: list[dict[str, Any]] = []
    first_seed_failures: list[dict[str, Any]] = []
    for s_idx, seed in enumerate(seeds):
        if dry_mode is not None:
            grades = _run_dry_seed(episodes, dry_mode, args.max_calls)
            last_json_grades, failures = grades, []
            traces = [{"cut_at_token_limit": False, "retrieved_sufficient": None} for _ in grades]
        else:
            grades, last_json_grades, traces, failures = _run_model_seed(
                model,
                tokenizer,
                episodes,
                seed=seed,
                max_turns=max_turns,
                max_calls=args.max_calls,
                batch_size=args.batch_size,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                enable_thinking=args.enable_thinking,
                control=args.control,
            )
        if s_idx == 0:
            first_seed_failures = failures
        last_json = summarize_triage_grades(last_json_grades, cases_by_id, args.review_budget)
        per_seed.append(
            {
                "seed": seed,
                **summarize_triage_grades(grades, cases_by_id, args.review_budget),
                **{f"last_json_{key}": last_json[key] for key in LAST_JSON_KEYS},
            }
        )
        per_case += [
            {
                "seed": seed,
                "case_id": g.case_id,
                "variant": cases_by_id[g.case_id].get("variant"),
                "expected": g.expected_disposition,
                "predicted": g.pred_disposition,
                "risk_score": g.risk_score,
                "passed": g.passed,
                "reward": g.total_reward,
                "sufficient_evidence": g.sufficient_evidence,
                "tool_calls": g.tool_calls,
                "json_valid": g.json_valid,
                "last_json_predicted": lj.pred_disposition,
                "last_json_passed": lj.passed,
                **trace,
            }
            for g, lj, trace in zip(grades, last_json_grades, traces, strict=True)
        ]

    def _agg(key: str) -> tuple[float, float]:
        vals = [r[key] for r in per_seed]
        return round(statistics.mean(vals), 2), (round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0)

    headline = {}
    for key in (
        "verified_incident_recall_at_review_budget",
        "strict_pass_rate",
        "composite_score",
        "analyst_workload_rate",
        "disposition_accuracy",
        "risk_ranked_recall_top_half_legacy",
        *(f"last_json_{key}" for key in LAST_JSON_KEYS),
    ):
        headline[f"{key}_mean"], headline[f"{key}_std"] = _agg(key)

    report = {
        "model": args.model or f"dry-run-{dry_mode}",
        "control": args.control,
        "chat_template": args.chat_template,
        "eval_data": args.eval_data,
        "case_count": len(episodes),
        "first_case_per_group": args.first_case_per_group,
        "seeds": seeds,
        "decoding": {
            "temperature": args.temperature,
            "max_new_tokens": args.max_new_tokens,
            "enable_thinking": args.enable_thinking,
            "batch_size": args.batch_size,
        },
        "max_calls": args.max_calls,
        "max_turns": max_turns,
        "review_budget": args.review_budget,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        **headline,
        "invalid_response_rate": round(100 * sum(not c["json_valid"] for c in per_case) / len(per_case), 2),
        "cut_at_token_limit_rate": round(100 * sum(c["cut_at_token_limit"] for c in per_case) / len(per_case), 2),
        "retrieved_sufficient_rate": (
            None
            if dry_mode is not None
            else round(100 * sum(c["retrieved_sufficient"] for c in per_case) / len(per_case), 2)
        ),
        "reward_groups": None if dry_mode is not None or len(seeds) < 2 else reward_group_report(per_case),
        "per_seed": per_seed,
        "per_case": per_case,
        "sample_failures_seed0": first_seed_failures,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
