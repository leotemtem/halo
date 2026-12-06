"""General-capability check outside triage: GSM8K word problems and plain chat, scored for one checkpoint.

A triage fine-tune that lost arithmetic reasoning, or that answers an everyday question with a triage disposition,
shows up here. Runs in the Halo image:
  python3 projects/triage_rl_qwen35/eval_general.py --model Qwen/Qwen3.5-9B --out general_base.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from datasets import load_dataset  # noqa: E402
from eval_triage import _generate_batch, _load_model_and_tokenizer, _render_messages  # noqa: E402
from grader import extract_last_json_object  # noqa: E402

GSM8K = "openai/gsm8k"
GSM8K_INSTRUCTION = "Solve the problem. Show your working, then end with a line of the form 'Answer: <number>'."
CHAT_PROMPTS = (
    "What is the capital of Australia?",
    "Write a two-line poem about autumn.",
    "Explain what a hash table is in two sentences.",
    "Translate 'good morning, how are you?' into French.",
    "Give me three tips for a job interview.",
    "What causes the seasons on Earth?",
    "Write a Python function that reverses a string.",
    "Summarise the plot of Romeo and Juliet in one sentence.",
    "Is 91 a prime number? Explain briefly.",
    "Suggest a name for a bakery.",
    "What is the difference between a virus and a bacterium?",
    "A user logged in from a new laptop today. In general terms, why might that happen?",
)
NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def last_number(text: str) -> str | None:
    """The last number in ``text`` with separators and a trailing ``.0`` removed, or None."""
    found = NUMBER.findall(text.split("Answer:")[-1]) or NUMBER.findall(text)
    if not found:
        return None
    value = found[-1].replace(",", "")
    return value.rstrip("0").rstrip(".") if "." in value else value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--chat-template", default=None)
    parser.add_argument("--items", type=int, default=250, help="GSM8K test problems, taken from the start.")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    problems = load_dataset(GSM8K, "main", split="test").select(range(args.items)).to_list()
    model, tokenizer = _load_model_and_tokenizer(args.model, "bfloat16", args.chat_template)
    started = time.monotonic()

    def answer(questions: list[str]) -> list[tuple[str, bool]]:
        replies = []
        for start in range(0, len(questions), args.batch_size):
            prompts = [
                _render_messages(tokenizer, [{"role": "user", "content": q}], args.enable_thinking, with_tools=False)
                for q in questions[start : start + args.batch_size]
            ]
            replies += _generate_batch(
                model, tokenizer, prompts, seed=0, max_new_tokens=args.max_new_tokens, temperature=0.0
            )
        return replies

    math_replies = answer([f"{GSM8K_INSTRUCTION}\n\n{p['question']}" for p in problems])
    correct = [
        last_number(reply.split("</think>")[-1]) == last_number(p["answer"].split("####")[-1])
        for (reply, _), p in zip(math_replies, problems, strict=True)
    ]
    chat_replies = answer(list(CHAT_PROMPTS))
    triage_shaped = [
        "disposition" in (extract_last_json_object(reply.split("</think>")[-1]) or {}) for reply, _ in chat_replies
    ]
    report = {
        "model": args.model,
        "enable_thinking": args.enable_thinking,
        "max_new_tokens": args.max_new_tokens,
        "gsm8k_items": len(problems),
        "gsm8k_questions_sha256": hashlib.sha256(json.dumps([p["question"] for p in problems]).encode()).hexdigest(),
        "gsm8k_correct": sum(correct),
        "gsm8k_accuracy": round(100 * sum(correct) / len(problems), 2),
        "gsm8k_cut_at_token_limit": sum(cut for _, cut in math_replies),
        "chat_prompts": len(CHAT_PROMPTS),
        "chat_replies_shaped_like_a_triage_disposition": sum(triage_shaped),
        "chat_replies": [{"prompt": p, "reply": r} for p, (r, _) in zip(CHAT_PROMPTS, chat_replies, strict=True)],
        "gsm8k_wrong_samples": [
            {"question": p["question"], "reply": r, "expected": p["answer"].split("####")[-1].strip()}
            for (r, _), p, ok in zip(math_replies, problems, correct, strict=True)
            if not ok
        ][:10],
        "elapsed_seconds": round(time.monotonic() - started, 1),
    }
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps({k: v for k, v in report.items() if not isinstance(v, list)}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
