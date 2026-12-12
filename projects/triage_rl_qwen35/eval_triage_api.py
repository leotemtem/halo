"""Scores a hosted model on the triage task through an OpenAI-compatible chat API, as a zero-shot comparator.

The system prompt, tools, call budget, turn limit and grader are the frozen evaluator's; only generation differs: the
provider's own chat template and tool-call format, and its own sampling at the requested temperature. Experimental,
outside the judged path. The key is read from OPEN_ROUTER_KEY and never written anywhere:
  python3 projects/triage_rl_qwen35/eval_triage_api.py --model <provider/model> --eval-data <env_fresh.jsonl> \
      --max-cost 3.0 --out <report.json>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from grader import REVIEW_BUDGET, TriageGrade, grade_triage_episode, summarize_triage_grades  # noqa: E402
from investigation import snapshot_of  # noqa: E402
from tools import DEFAULT_MAX_CALLS, TOOL_SCHEMAS, TRIAGE_SYSTEM_PROMPT, ReplaySession  # noqa: E402

API_URL = "https://openrouter.ai/api/v1/chat/completions"
KEY_VARIABLE = "OPEN_ROUTER_KEY"
CALLS_PER_TURN = 2
ATTEMPTS = 8
# A rate-limited request waits this long times the attempt number before it is sent again.
RATE_LIMIT_WAIT = 20

spent = {"cost": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "requests": 0}
spent_lock = threading.Lock()


class BudgetReached(RuntimeError):
    """The run's cost reached ``--max-cost``."""


def load_episodes(path: Path) -> list[dict[str, Any]]:
    episodes = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            answer = json.loads(row["answer"]) if isinstance(row["answer"], str) else dict(row["answer"])
            episodes.append({"prompt": row["prompt"], **answer})
    return episodes


def complete(key: str, body: dict[str, Any], max_cost: float) -> dict[str, Any]:
    """One chat completion's message, with the cost and tokens added to the run's totals. Raises when the provider
    keeps failing or the run's cost has reached ``max_cost``.
    """
    with spent_lock:
        if spent["cost"] >= max_cost:
            raise BudgetReached(f"cost reached {max_cost} USD")
    request = urllib.request.Request(  # noqa: S310
        API_URL,
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    error = ""
    for attempt in range(ATTEMPTS):
        try:
            with urllib.request.urlopen(request, timeout=300) as response:  # noqa: S310
                reply = json.load(response)
        except urllib.error.HTTPError as failure:
            error = f"HTTP {failure.code}: {failure.read().decode(errors='replace')[:300]}"
            if failure.code in (400, 401, 402, 403, 404):
                break
            if failure.code == 429:
                time.sleep(RATE_LIMIT_WAIT * (attempt + 1))
                continue
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as failure:
            error = repr(failure)
        else:
            if reply.get("choices"):
                usage = reply.get("usage") or {}
                with spent_lock:
                    spent["cost"] += float(usage.get("cost") or 0.0)
                    spent["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
                    spent["completion_tokens"] += int(usage.get("completion_tokens") or 0)
                    spent["requests"] += 1
                return reply["choices"][0]
            error = json.dumps(reply.get("error") or reply)[:300]
        time.sleep(2**attempt)
    raise RuntimeError(error)


def run_episode(key: str, episode: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """One investigation: the model's turns against the replayed tools, then the grade of its last reply."""
    session = ReplaySession(snapshot_of(episode), max_calls=args.max_calls)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
        {"role": "user", "content": episode["prompt"]},
    ]
    final, cut, done, error = "", False, False, None
    max_turns = args.max_calls + 2
    for turn in range(max_turns):
        body = {
            "model": args.model,
            "messages": messages,
            "tools": TOOL_SCHEMAS,
            "temperature": args.temperature,
            "seed": args.seed,
            "max_tokens": args.max_new_tokens,
            "usage": {"include": True},
        }
        if args.reasoning != "default":
            body["reasoning"] = {"enabled": False} if args.reasoning == "off" else {"effort": args.reasoning}
        try:
            choice = complete(key, body, args.max_cost)
        except BudgetReached:
            raise
        except RuntimeError as failure:
            error = str(failure)
            break
        message = choice["message"]
        calls = message.get("tool_calls") or []
        if calls and turn < max_turns - 1:
            kept = calls[:CALLS_PER_TURN]
            messages.append({"role": "assistant", "content": message.get("content") or "", "tool_calls": kept})
            for call in kept:
                try:
                    arguments = json.loads(call["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    arguments = {}
                observation = session.call_tool(call["function"]["name"], arguments)
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": observation})
        else:
            final, cut, done = message.get("content") or "", choice.get("finish_reason") == "length", True
            break

    def grade(json_anywhere: bool) -> TriageGrade:
        return grade_triage_episode(
            case_id=episode["id"],
            scenario_family=episode["scenario_family"],
            reference=episode["reference"],
            final_response=final,
            retrieved_evidence_ids=session.retrieved_evidence_ids,
            tool_calls=len(session.call_history),
            duplicate_calls=session.duplicate_calls,
            invalid_calls=session.invalid_calls,
            truncated=not done,
            json_anywhere=json_anywhere,
        )

    # The frozen evaluator's two readings: the reply must be the JSON object alone, or its last such object counts.
    return {"grade": grade(False), "last_json_grade": grade(True), "cut": cut, "error": error}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--eval-data", type=Path, required=True)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--reasoning", default="off", help="off, default, or an effort the provider accepts.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-cost", type=float, required=True, help="Stop when the run has cost this many USD.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    key = os.environ.get(KEY_VARIABLE)
    if not key:
        raise SystemExit(f"{KEY_VARIABLE} is not set")

    episodes = load_episodes(args.eval_data)[: args.max_cases]
    started = time.monotonic()
    with ThreadPoolExecutor(args.workers) as pool:
        results = list(pool.map(lambda episode: run_episode(key, episode, args), episodes))
    grades = [result["grade"] for result in results]
    last_json_grades = [result["last_json_grade"] for result in results]
    cases = {episode["id"]: episode for episode in episodes}
    report = {
        "model": args.model,
        "served_by": "OpenRouter chat completions; the provider's chat template, tool-call format and sampling",
        "eval_data": str(args.eval_data),
        "case_count": len(episodes),
        "seeds": [args.seed],
        "decoding": {
            "temperature": args.temperature,
            "max_new_tokens": args.max_new_tokens,
            "reasoning": args.reasoning,
            "max_calls": args.max_calls,
            "max_turns": args.max_calls + 2,
        },
        "summary": summarize_triage_grades(grades, cases, REVIEW_BUDGET),
        "last_json_summary": summarize_triage_grades(last_json_grades, cases, REVIEW_BUDGET),
        "request_errors": sum(result["error"] is not None for result in results),
        "first_request_error": next((result["error"] for result in results if result["error"]), None),
        "cut_at_token_limit": sum(result["cut"] for result in results),
        "usage": {**spent, "cost": round(spent["cost"], 4)},
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "per_case": [
            {
                "seed": args.seed,
                "case_id": grade.case_id,
                "variant": cases[grade.case_id].get("variant"),
                "expected": grade.expected_disposition,
                "predicted": grade.pred_disposition,
                "risk_score": grade.risk_score,
                "passed": grade.passed,
                "sufficient_evidence": grade.sufficient_evidence,
                "tool_calls": grade.tool_calls,
                "json_valid": grade.json_valid,
                "last_json_predicted": result["last_json_grade"].pred_disposition,
                "last_json_passed": result["last_json_grade"].passed,
                "request_error": result["error"] is not None,
            }
            for grade, result in zip(grades, results, strict=True)
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_case"}, indent=2))  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
