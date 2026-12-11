"""Writes triage training rows from a checkpoint's own investigations of the frozen training cases.

The checkpoint investigates every case of the GRPO training pool once at temperature 0 with the evaluator's own loop
settings, and each investigation the grader passes becomes one supervised row: the tool calls it made, the records it
read and its final reply. A later stage replays these rows so it keeps that checkpoint's triage behaviour. No dev,
final or fresh-draw case is read:
  python3 projects/triage_rl_qwen35/build_replay_data.py --model <merged checkpoint> --cases <env_rl_train.jsonl> \
      --out-dir <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_triage as generative  # noqa: E402
from build_triage_data import rows_digest, write_jsonl  # noqa: E402
from grader import grade_triage_episode  # noqa: E402
from investigation import snapshot_of  # noqa: E402
from tools import DEFAULT_MAX_CALLS, TOOL_SCHEMAS, TRIAGE_SYSTEM_PROMPT, ReplaySession  # noqa: E402

# The evaluator's default: the call budget plus two, so a final reply always has a turn left.
MAX_TURNS = DEFAULT_MAX_CALLS + 2
MAX_NEW_TOKENS = 1536


def investigate(model: Any, tokenizer: Any, cases: list[dict[str, Any]], batch_size: int) -> list[dict[str, Any]]:
    """Each case's conversation and final reply after the checkpoint has investigated it greedily."""
    states = [
        {
            "case": case,
            "session": ReplaySession(snapshot_of(case), max_calls=DEFAULT_MAX_CALLS),
            "messages": [
                {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
                {"role": "user", "content": case["prompt"]},
            ],
            "reply": None,
        }
        for case in cases
    ]
    for turn in range(MAX_TURNS):
        active = [state for state in states if state["reply"] is None]
        for start in range(0, len(active), batch_size):
            chunk = active[start : start + batch_size]
            prompts = [
                generative._render_messages(tokenizer, state["messages"], False, with_tools=True)  # noqa: SLF001
                for state in chunk
            ]
            replies = generative._generate_batch(  # noqa: SLF001
                model,
                tokenizer,
                prompts,
                seed=42 + turn * 1000 + start,
                max_new_tokens=MAX_NEW_TOKENS,
                temperature=0.0,
            )
            for state, (reply, _cut) in zip(chunk, replies, strict=True):
                calls = generative.parse_qwen_tool_calls(reply)
                if not calls or turn == MAX_TURNS - 1:
                    state["reply"] = reply
                    continue
                call_objects, results = [], []
                for index, (name, arguments) in enumerate(calls[:2]):
                    call_id = f"call_{turn}_{index}"
                    function = {"name": name, "arguments": arguments}
                    call_objects.append({"id": call_id, "type": "function", "function": function})
                    content = state["session"].call_tool(name, arguments)
                    results.append({"role": "tool", "tool_call_id": call_id, "name": name, "content": content})
                state["messages"] += [{"role": "assistant", "content": "", "tool_calls": call_objects}, *results]
    return states


def serialized(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The conversation with tool-call arguments as JSON text, the form the supervised rows store."""
    out = []
    for message in messages:
        if "tool_calls" in message:
            calls = [
                {**call, "function": {**call["function"], "arguments": json.dumps(call["function"]["arguments"])}}
                for call in message["tool_calls"]
            ]
            message = {**message, "tool_calls": calls}
        out.append(message)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--cases", required=True, help="env_rl_train.jsonl of build_triage_data.py.")
    parser.add_argument("--chat-template", default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    cases = generative.load_eval_episodes(args.cases)
    if any(not case["id"].startswith(("train-", "rl_train-")) for case in cases):
        raise SystemExit("replay rows are built from training cases only")
    model, tokenizer = generative._load_model_and_tokenizer(args.model, "bfloat16", args.chat_template)  # noqa: SLF001
    rows, kept, seen = [], Counter(), Counter()
    for state in investigate(model, tokenizer, cases, args.batch_size):
        case, session = state["case"], state["session"]
        grade = grade_triage_episode(
            case_id=case["id"],
            scenario_family=case["scenario_family"],
            reference=case["reference"],
            final_response=state["reply"],
            retrieved_evidence_ids=session.retrieved_evidence_ids,
            tool_calls=len(session.call_history),
            duplicate_calls=session.duplicate_calls,
            invalid_calls=session.invalid_calls,
        )
        bucket = f"{case.get('variant')}/{grade.expected_disposition}"
        seen[bucket] += 1
        if not grade.passed:
            continue
        kept[bucket] += 1
        rows.append(
            {
                "id": f"replay-{case['id']}",
                "scenario_family": case["scenario_family"],
                "tools": json.dumps(TOOL_SCHEMAS),
                "messages": [*serialized(state["messages"]), {"role": "assistant", "content": state["reply"]}],
            }
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "replay_train.jsonl", rows)
    report = {
        "model": args.model,
        "cases": len(cases),
        "rows_kept": len(rows),
        "kept_by_variant_and_expected": {key: [kept[key], seen[key]] for key in sorted(seen)},
        "decoding": {"temperature": 0.0, "max_new_tokens": MAX_NEW_TOKENS, "max_turns": MAX_TURNS},
        "replay_train_digest": rows_digest(rows),
    }
    (args.out_dir / "replay_build_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
