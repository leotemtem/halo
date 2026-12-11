"""Decision-mode inference for alert triage: the model picks among typed options and writes no free text.

Each turn the decoder may only continue one of a fixed set of strings: a lookup of a source not yet read, or a
disposition, a risk score and evidence ids drawn from the records retrieved. The harness fills tool arguments and
renders the rationale. The frozen grader scores the assembled reply. Experimental, outside the judged entry point:
  python3 projects/triage_rl_qwen35/decide_triage.py --model <model> --eval-data <env_dev.jsonl> \
      --chat-template jinja-templates/qwen3/qwen3.5-native.jinja --out <report.json>
"""

from __future__ import annotations

import argparse
import copy
import json
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import eval_triage as generative  # noqa: E402
from grader import REVIEW_BUDGET, TriageGrade, grade_triage_episode, summarize_triage_grades  # noqa: E402
from investigation import TOOL_BY_SOURCE, call_arguments, snapshot_of  # noqa: E402
from runbook import SOURCES, find_alert_signin  # noqa: E402
from tools import DEFAULT_MAX_CALLS, TOOL_SCHEMAS, TRIAGE_SYSTEM_PROMPT, ReplaySession  # noqa: E402

DISPOSITIONS = ("escalate", "dismiss", "request_analyst_review")
# The fine-tuned models reply as ``json.dumps(reply, indent=2)`` writes it, so the grammar spells that layout.
DECIDE_OPENING = '{\n  "disposition": "'
# Tokens of the model's own ranking tried at each step before the decoder forces an option's next token.
TOP_K = 16
# A final reply at the longest: the opening, a disposition, a score and every id three lookups can return.
MAX_DECISION_TOKENS = 256
SOURCE_BY_TOOL = {tool: source for source, tool in TOOL_BY_SOURCE.items()}


@dataclass
class DecisionState:
    """Where one alert's turn stands in the typed reply, and what it has chosen so far."""

    tools: tuple[str, ...]
    evidence: tuple[str, ...]
    stage: str = "step"
    buffer: str = ""
    tool: str | None = None
    disposition: str | None = None
    risk_score: int | None = None
    cited: tuple[str, ...] = ()
    failed: bool = False
    forced_tokens: int = 0
    # Where the model's top tokens left the grammar: the stage, the text so far and the tokens it preferred.
    forced_at: list[dict[str, Any]] = field(default_factory=list)
    # Probability mass the model's own top tokens put on legal continuations at each open choice, by stage.
    legal_mass: dict[str, float] = field(default_factory=dict)
    # Renormalised over the legal continuations: P(decide now) at the turn's start, and P(disposition).
    decide_probability: float | None = None
    disposition_probabilities: dict[str, float] = field(default_factory=dict)

    def options(self) -> list[str]:
        """Every string the reply may continue with at this stage. No option is a prefix of another."""
        if self.stage == "step":
            return [f"<tool_call>\n<function={tool}>" for tool in self.tools] + [DECIDE_OPENING]
        if self.stage == "disposition":
            return [f'{name}",\n  "risk_score": ' for name in DISPOSITIONS]
        if self.stage == "risk":
            return [f'{score},\n  "evidence_ids": [' for score in range(101)]
        if self.stage == "evidence":
            left = [eid for eid in self.evidence if eid not in self.cited]
            lead = ",\n    " if self.cited else "\n    "
            return [f'{lead}"{eid}"' for eid in left] + ["\n  ]" if self.cited else "]"]
        return []

    def commit(self, option: str) -> None:
        if self.stage == "step":
            if option == DECIDE_OPENING:
                self.stage = "disposition"
            else:
                self.tool = option[option.index("=") + 1 : -1]
                self.stage = "done"
        elif self.stage == "disposition":
            self.disposition = option.split('"', 1)[0]
            self.stage = "risk"
        elif self.stage == "risk":
            self.risk_score = int(option.split(",", 1)[0])
            self.stage = "evidence"
        elif option.endswith("]"):
            self.stage = "done"
        else:
            self.cited += (option.strip(',\n "'),)

    def advance(self, text: str) -> bool:
        """Consumes ``text`` if the reply so far plus ``text`` is still the start of a legal reply. A token may end
        one option and begin the next; text past the end of the reply is refused.
        """
        while text:
            if self.stage == "done":
                return False
            grown = self.buffer + text
            options = self.options()
            if any(option.startswith(grown) and option != grown for option in options):
                self.buffer = grown
                return True
            finished = next((option for option in options if grown.startswith(option)), None)
            if finished is None:
                return False
            self.commit(finished)
            self.buffer, text = "", grown[len(finished) :]
        return True

    def lookahead(self, text: str) -> DecisionState | None:
        trial = copy.copy(self)
        return trial if trial.advance(text) else None


class DecisionProcessor:
    """Logits processor for ``generate``: at every step each row keeps only the best-ranked token that continues a
    legal reply, so the cache is the one greedy decoding uses. A row whose reply is complete is given the end token.
    """

    def __init__(self, tokenizer: Any, states: list[DecisionState], end_token_id: int) -> None:
        self.tokenizer = tokenizer
        self.states = states
        self.end_token_id = end_token_id

    def __call__(self, input_ids: Any, scores: Any) -> Any:
        probabilities = scores.float().softmax(dim=-1)
        top_p, top_ids = probabilities.topk(TOP_K, dim=-1)
        for row, state in enumerate(self.states):
            if state.stage == "done" or state.failed:
                chosen = self.end_token_id
            else:
                token_id, self.states[row] = choose_token(
                    self.tokenizer, state, top_p[row].tolist(), top_ids[row].tolist(), probabilities[row]
                )
                chosen = self.end_token_id if token_id is None else token_id
            scores[row, :] = float("-inf")
            scores[row, chosen] = 0.0
        return scores


def choose_token(
    tokenizer: Any, state: DecisionState, top_p: list[float], top_ids: list[int], full: Any
) -> tuple[int | None, DecisionState]:
    """The best-ranked token that continues a legal reply and the state after it, or ``None`` and the state marked
    failed when no legal token exists. Records the probabilities at a turn's open choices on the state.
    """
    legal = []
    for probability, token_id in zip(top_p, top_ids, strict=True):
        text = tokenizer.decode([token_id])
        trial = state.lookahead(text) if text else None
        if trial is not None:
            legal.append((probability, token_id, trial))
    if not legal:
        # The model's ranking left every legal reply: force the likeliest first token of what remains.
        state.forced_tokens += 1
        preferred = [tokenizer.decode([token_id]) for token_id in top_ids[:4]]
        state.forced_at.append({"stage": state.stage, "buffer": state.buffer[-40:], "preferred": preferred})
        for option in state.options():
            if not option.startswith(state.buffer):
                continue
            token_id = tokenizer.encode(option[len(state.buffer) :], add_special_tokens=False)[0]
            trial = state.lookahead(tokenizer.decode([token_id]))
            if trial is not None:
                legal.append((float(full[token_id]), token_id, trial))
        if not legal:
            state.failed = True
            return None, state
    mass = sum(probability for probability, _, _ in legal)
    if not state.buffer and state.stage in ("step", "disposition"):
        state.legal_mass[state.stage] = mass
        if state.stage == "step":
            state.decide_probability = sum(p for p, _, trial in legal if _decides(trial)) / mass
        else:
            shares = dict.fromkeys(DISPOSITIONS, 0.0)
            for probability, _, trial in legal:
                names = [n for n in DISPOSITIONS if trial.disposition == n or n.startswith(trial.buffer)]
                if len(names) == 1:
                    shares[names[0]] += probability / mass
            state.disposition_probabilities = shares
    _, token_id, trial = max(legal, key=lambda item: item[0])
    trial.forced_tokens, trial.legal_mass = state.forced_tokens, state.legal_mass
    trial.decide_probability = state.decide_probability
    trial.disposition_probabilities = state.disposition_probabilities
    return token_id, trial


def _decides(trial: DecisionState) -> bool:
    """Whether a state one token into a turn is on the way to a disposition and not to a lookup."""
    return trial.stage != "step" or DECIDE_OPENING.startswith(trial.buffer)


def render_rationale(disposition: str, cited: tuple[str, ...]) -> str:
    """The harness's own sentence: decision mode asks the model for no prose."""
    records = ", ".join(cited) if cited else "no record"
    return f"Decision-mode reply rendered by the harness: {disposition} rests on {records}."


def offered_tools(
    episode: dict[str, Any], session: ReplaySession, device_id: str | None, max_calls: int
) -> tuple[str, ...]:
    """Lookups the turn may choose: sources not read yet whose arguments are known, while the budget lasts."""
    if len(session.call_history) >= max_calls:
        return ()
    called = {SOURCE_BY_TOOL[call["tool"]] for call in session.call_history}
    return tuple(
        TOOL_BY_SOURCE[source]
        for source in SOURCES
        if source not in called and call_arguments(source, episode["alert"], device_id) is not None
    )


def _new_row(episode: dict[str, Any], max_calls: int) -> dict[str, Any]:
    messages = [{"role": "system", "content": TRIAGE_SYSTEM_PROMPT}, {"role": "user", "content": episode["prompt"]}]
    return {
        "episode": episode,
        "session": ReplaySession(snapshot_of(episode), max_calls=max_calls),
        "messages": messages,
        "device_id": episode["alert"]["device_id"],
        "final": None,
        "turns": [],
    }


def _apply_lookup(row: dict[str, Any], tool: str, turn: int) -> None:
    """Runs the chosen lookup with arguments the harness derives, and appends the call and its result."""
    source = SOURCE_BY_TOOL[tool]
    arguments = call_arguments(source, row["episode"]["alert"], row["device_id"])
    result = row["session"].call_tool(tool, arguments)
    if source == "signin_history" and row["device_id"] is None:
        current = find_alert_signin(json.loads(result), row["episode"]["alert"])
        row["device_id"] = current["device_id"] if current else None
    call_id = f"t{turn}_0"
    call = {"id": call_id, "type": "function", "function": {"name": tool, "arguments": arguments}}
    row["messages"].append({"role": "assistant", "content": "", "tool_calls": [call]})
    row["messages"].append({"role": "tool", "tool_call_id": call_id, "name": tool, "content": result})


def _grade_rows(rows: list[dict[str, Any]]) -> tuple[list[TriageGrade], list[dict[str, Any]]]:
    grades, traces = [], []
    for row in rows:
        episode, session, final = row["episode"], row["session"], row["final"]
        reply = (
            ""
            if final is None or final.failed
            else json.dumps(
                {
                    "disposition": final.disposition,
                    "risk_score": final.risk_score,
                    "evidence_ids": list(final.cited),
                    "rationale": render_rationale(final.disposition, final.cited),
                }
            )
        )
        grades.append(
            grade_triage_episode(
                case_id=episode["id"],
                scenario_family=episode["scenario_family"],
                reference=episode["reference"],
                final_response=reply,
                retrieved_evidence_ids=session.retrieved_evidence_ids,
                tool_calls=len(session.call_history),
                duplicate_calls=session.duplicate_calls,
                invalid_calls=session.invalid_calls,
                truncated=final is None,
                json_anywhere=False,
            )
        )
        deciding = {eid for ids in episode["reference"]["sufficient_evidence_sets"] for eid in ids}
        cited = () if final is None else final.cited
        traces.append(
            {
                "failed": final is None or final.failed,
                "retrieved": len(session.retrieved_evidence_ids),
                "cited": len(cited),
                "cited_in_a_deciding_set": sum(eid in deciding for eid in cited),
                "retrieved_sufficient": any(
                    set(ids) <= session.retrieved_evidence_ids
                    for ids in episode["reference"]["sufficient_evidence_sets"]
                ),
                "forced_tokens": sum(state.forced_tokens for state in row["turns"]),
                "forced_at": [event for state in row["turns"] for event in state.forced_at],
                "decide_probabilities": [state.decide_probability for state in row["turns"]],
                "legal_mass_min": min(
                    (mass for state in row["turns"] for mass in state.legal_mass.values()), default=None
                ),
                "disposition_probabilities": {} if final is None else final.disposition_probabilities,
            }
        )
    return grades, traces


def _decode_turn(model: Any, tokenizer: Any, prompts: list[str], states: list[DecisionState]) -> int:
    """Runs one constrained turn for a batch; the states are advanced in place. Returns the decode steps taken."""
    import torch  # noqa: PLC0415

    inputs = tokenizer(prompts, return_tensors="pt", padding=True)
    device = next(model.parameters()).device
    inputs = {key: value.to(device) for key, value in inputs.items()}
    processor = DecisionProcessor(tokenizer, states, tokenizer.eos_token_id)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_DECISION_TOKENS,
            do_sample=False,
            logits_processor=[processor],
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    for state in processor.states:
        state.failed = state.failed or state.stage != "done"
    states[:] = processor.states
    return out.shape[1] - inputs["input_ids"].shape[1]


def run_decision_mode(
    model: Any, tokenizer: Any, episodes: list[dict[str, Any]], *, max_calls: int, batch_size: int
) -> tuple[list[TriageGrade], list[dict[str, Any]], int]:
    """Every episode through decision mode. Returns the grades, one trace per episode and the decode steps taken."""
    rows = [_new_row(episode, max_calls) for episode in episodes]
    decode_steps = 0
    for turn in range(max_calls + 1):
        active = [row for row in rows if row["final"] is None]
        for start in range(0, len(active), batch_size):
            chunk = active[start : start + batch_size]
            states = [
                DecisionState(
                    tools=offered_tools(row["episode"], row["session"], row["device_id"], max_calls),
                    evidence=tuple(sorted(row["session"].retrieved_evidence_ids)),
                )
                for row in chunk
            ]
            prompts = [
                tokenizer.apply_chat_template(
                    row["messages"],
                    tools=TOOL_SCHEMAS,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for row in chunk
            ]
            decode_steps += _decode_turn(model, tokenizer, prompts, states)
            for row, state in zip(chunk, states, strict=True):
                row["turns"].append(state)
                if state.failed or state.tool is None:
                    row["final"] = state
                    continue
                _apply_lookup(row, state.tool, turn)

    grades, traces = _grade_rows(rows)
    return grades, traces, decode_steps


class PromptCache:
    """The model's state after a token prefix, for one sequence. ``extend`` feeds more tokens in place and returns
    the next-token logits; ``fork`` copies the state, so a turn can read ahead without disturbing the history.
    """

    def __init__(self, model: Any, token_ids: list[int] | None = None, cache: Any = None) -> None:
        self.model = model
        self.token_ids = list(token_ids or [])
        self.cache = cache
        self.forwards = 0
        self.tokens_fed = 0

    def extend(self, token_ids: list[int]) -> Any:
        import torch  # noqa: PLC0415

        device = next(self.model.parameters()).device
        with torch.no_grad():
            out = self.model(
                input_ids=torch.tensor([token_ids], device=device), past_key_values=self.cache, use_cache=True
            )
        self.cache = out.past_key_values
        self.token_ids += token_ids
        self.forwards += 1
        self.tokens_fed += len(token_ids)
        return out.logits[0, -1]

    def fork(self) -> PromptCache:
        return PromptCache(self.model, self.token_ids, copy.deepcopy(self.cache))


class CachedDecider:
    """Decision mode for one alert at a time over a cached prompt: text every legal reply shares is fed in one
    forward, a token is read only where the options differ, and nothing is fed after the last choice.
    """

    def __init__(self, model: Any, tokenizer: Any, max_calls: int) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.max_calls = max_calls
        self.shared_prefix: PromptCache | None = None
        self.cache_rebuilds = 0
        self._token_ids: dict[str, list[int]] = {}

    def _encode(self, text: str) -> list[int]:
        if text not in self._token_ids:
            self._token_ids[text] = self.tokenizer.encode(text, add_special_tokens=False)
        return self._token_ids[text]

    def _render(self, messages: list[dict[str, Any]], generation_prompt: bool) -> list[int]:
        text = self.tokenizer.apply_chat_template(
            messages,
            tools=TOOL_SCHEMAS,
            tokenize=False,
            add_generation_prompt=generation_prompt,
            enable_thinking=False,
        )
        return self.tokenizer.encode(text, add_special_tokens=False)

    def share_prefix(self, episodes: list[dict[str, Any]]) -> None:
        """Caches the tokens every alert's prompt starts with: the system prompt and the tool schemas."""
        first, second = (
            self._render(_new_row(episode, self.max_calls)["messages"], False) for episode in episodes[:2]
        )
        length = next(
            (i for i, (a, b) in enumerate(zip(first, second, strict=False)) if a != b), min(len(first), len(second))
        )
        self.shared_prefix = PromptCache(self.model)
        self.shared_prefix.extend(first[:length])

    def _context(self, token_ids: list[int]) -> PromptCache:
        """A cache that covers ``token_ids``, grown from the shared prefix when they start with it."""
        shared = self.shared_prefix
        if shared is not None and token_ids[: len(shared.token_ids)] == shared.token_ids:
            context = shared.fork()
            if len(token_ids) > len(shared.token_ids):
                context.extend(token_ids[len(shared.token_ids) :])
            return context
        context = PromptCache(self.model)
        context.extend(token_ids)
        return context

    def decode_turn(self, work: PromptCache, logits: Any, state: DecisionState) -> DecisionState:
        while state.stage != "done":
            remainders = [o[len(state.buffer) :] for o in state.options() if o.startswith(state.buffer)]
            if len(remainders) == 1 and state.lookahead(remainders[0]).stage == "done":
                state.advance(remainders[0])
                break
            encoded = [self._encode(remainder) for remainder in remainders]
            shared = 0
            while all(len(ids) > shared and ids[shared] == encoded[0][shared] for ids in encoded):
                shared += 1
            # The last shared token is left to the model: in running text it often merges with what follows,
            # as a closing quote does with the comma after it.
            shared -= 1
            if shared > 0:
                if not state.advance(self.tokenizer.decode(encoded[0][:shared])):
                    state.failed = True
                    break
                logits = work.extend(encoded[0][:shared])
                continue
            probabilities = logits.float().softmax(dim=-1)
            top_p, top_ids = probabilities.topk(TOP_K)
            token_id, state = choose_token(self.tokenizer, state, top_p.tolist(), top_ids.tolist(), probabilities)
            if token_id is None:
                break
            if state.stage != "done":
                logits = work.extend([token_id])
        return state

    def triage(self, episode: dict[str, Any]) -> dict[str, Any]:
        """One alert from the prompt to its final typed reply. The returned row carries the forwards and tokens."""
        row = _new_row(episode, self.max_calls)
        history = self._render(row["messages"], False)
        context = self._context(history)
        forwards, tokens = context.forwards, context.tokens_fed
        for turn in range(self.max_calls + 1):
            prompt = self._render(row["messages"], True)
            if prompt[: len(context.token_ids)] == context.token_ids:
                work = context.fork()
                logits = work.extend(prompt[len(context.token_ids) :])
            else:
                self.cache_rebuilds += 1
                work = self._context(prompt[:-1])
                logits = work.extend(prompt[-1:])
            state = DecisionState(
                tools=offered_tools(episode, row["session"], row["device_id"], self.max_calls),
                evidence=tuple(sorted(row["session"].retrieved_evidence_ids)),
            )
            state = self.decode_turn(work, logits, state)
            forwards, tokens = forwards + work.forwards, tokens + work.tokens_fed
            row["turns"].append(state)
            if state.failed or state.tool is None:
                row["final"] = state
                break
            _apply_lookup(row, state.tool, turn)
            history = self._render(row["messages"], False)
            before = context.forwards, context.tokens_fed
            if history[: len(context.token_ids)] == context.token_ids:
                context.extend(history[len(context.token_ids) :])
            else:
                self.cache_rebuilds += 1
                context = self._context(history)
                before = 0, 0
            forwards, tokens = forwards + context.forwards - before[0], tokens + context.tokens_fed - before[1]
        row["forwards"], row["tokens_fed"] = forwards, tokens
        return row

    def cache_agreement(self, episode: dict[str, Any]) -> dict[str, Any]:
        """Compares the next-token distribution at an alert's first choice with and without the cache."""
        row = _new_row(episode, self.max_calls)
        prompt = self._render(row["messages"], True)
        history = self._render(row["messages"], False)
        work = self._context(history).fork()
        cached = work.extend(prompt[len(history) :]).float().log_softmax(dim=-1)
        fresh = PromptCache(self.model).extend(prompt).float().log_softmax(dim=-1)
        top = fresh.topk(TOP_K).indices
        return {
            "same_top_token": bool(cached.argmax() == fresh.argmax()),
            "max_abs_log_probability_gap_top_k": round(float((cached[top] - fresh[top]).abs().max()), 5),
        }


def _timed(model: Any, run: Any) -> tuple[Any, float]:
    """``run()`` and its wall-clock seconds, with the GPU queue drained on both sides."""
    import torch  # noqa: PLC0415

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    started = time.perf_counter()
    result = run()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return result, time.perf_counter() - started


def _case_rows(
    grades: list[TriageGrade], cases: dict[str, dict[str, Any]], traces: list[dict[str, Any]]
) -> list[dict]:
    return [
        {
            "seed": 0,
            "case_id": g.case_id,
            "variant": cases[g.case_id].get("variant"),
            "expected": g.expected_disposition,
            "predicted": g.pred_disposition,
            "risk_score": g.risk_score,
            "passed": g.passed,
            "sufficient_evidence": g.sufficient_evidence,
            "tool_calls": g.tool_calls,
            "json_valid": g.json_valid,
            **trace,
        }
        for g, trace in zip(grades, traces, strict=True)
    ]


def _latency(seconds: list[float]) -> dict[str, float]:
    ordered = sorted(seconds)
    return {
        "alerts": len(ordered),
        "p50_seconds": round(statistics.median(ordered), 4),
        "p95_seconds": round(ordered[max(0, round(0.95 * len(ordered)) - 1)], 4),
        "mean_seconds": round(statistics.mean(ordered), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--eval-data", required=True)
    parser.add_argument("--chat-template", default=None)
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--generative-max-new-tokens", type=int, default=1536)
    parser.add_argument(
        "--skip-generative", action="store_true", help="Leave out the generative path at temperature 0."
    )
    parser.add_argument(
        "--latency-cases", type=int, default=24, help="First case of this many alert groups, at batch 1."
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    episodes = generative.load_eval_episodes(args.eval_data)[: args.max_cases]
    cases = {episode["id"]: episode for episode in episodes}
    model, tokenizer = generative._load_model_and_tokenizer(args.model, "bfloat16", args.chat_template)  # noqa: SLF001

    def decide(subset: list[dict[str, Any]], batch_size: int) -> Any:
        return run_decision_mode(model, tokenizer, subset, max_calls=args.max_calls, batch_size=batch_size)

    def generate(subset: list[dict[str, Any]], batch_size: int) -> Any:
        return generative._run_model_seed(  # noqa: SLF001
            model,
            tokenizer,
            subset,
            seed=42,
            max_turns=args.max_calls + 2,
            max_calls=args.max_calls,
            batch_size=batch_size,
            max_new_tokens=args.generative_max_new_tokens,
            temperature=0.0,
            enable_thinking=False,
        )

    paths = {"decision": decide} if args.skip_generative else {"decision": decide, "generative": generate}
    first_of_group: dict[str, dict[str, Any]] = {}
    for episode in episodes:
        first_of_group.setdefault(episode["group_id"], episode)
    latency_cases = list(first_of_group.values())[: args.latency_cases]

    report: dict[str, Any] = {
        "model": args.model,
        "eval_data": args.eval_data,
        "case_count": len(episodes),
        "max_calls": args.max_calls,
        "batch_size": args.batch_size,
        "top_k": TOP_K,
        "paths": {},
    }
    decider = CachedDecider(model, tokenizer, args.max_calls)
    decider.share_prefix(episodes)
    agreement = [decider.cache_agreement(episode) for episode in episodes[:3]]
    decider.triage(episodes[0])  # warm-up, not timed
    timed_rows = [_timed(model, lambda e=episode: decider.triage(e)) for episode in episodes]
    rows, seconds = [row for row, _ in timed_rows], [spent for _, spent in timed_rows]
    grades, traces = _grade_rows(rows)
    for trace, row in zip(traces, rows, strict=True):
        trace.update(forwards=row["forwards"], tokens_fed=row["tokens_fed"])
    report["paths"]["decision_cached"] = {
        "seconds_one_at_a_time": round(sum(seconds), 3),
        "alerts_per_second": round(len(episodes) / sum(seconds), 3),
        **summarize_triage_grades(grades, cases, REVIEW_BUDGET),
        "strict_passes": sum(g.passed for g in grades),
        "tool_calls_mean": round(statistics.mean(g.tool_calls for g in grades), 3),
        "latency_batch_1": _latency(seconds),
        "forwards_mean": round(statistics.mean(row["forwards"] for row in rows), 2),
        "tokens_fed_mean": round(statistics.mean(row["tokens_fed"] for row in rows), 1),
        "shared_prefix_tokens": len(decider.shared_prefix.token_ids),
        "cache_rebuilds": decider.cache_rebuilds,
        "cache_agreement": agreement,
        "per_case": _case_rows(grades, cases, traces),
    }
    for name, run in paths.items():
        run(episodes[: args.batch_size], args.batch_size)  # warm-up, not timed
        result, seconds = _timed(model, lambda run=run: run(episodes, args.batch_size))
        grades, traces = result[0], (result[1] if name == "decision" else result[2])
        entry = {
            "seconds_batched": round(seconds, 3),
            "alerts_per_second": round(len(episodes) / seconds, 3),
            **summarize_triage_grades(grades, cases, REVIEW_BUDGET),
            "strict_passes": sum(g.passed for g in grades),
            "tool_calls_mean": round(statistics.mean(g.tool_calls for g in grades), 3),
            "per_case": _case_rows(grades, cases, traces),
        }
        if name == "decision":
            entry["decode_steps"] = result[2]
        entry["latency_batch_1"] = _latency(
            [_timed(model, lambda e=episode, run=run: run([e], 1))[1] for episode in latency_cases]
        )
        report["paths"][name] = entry
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    summary = {k: {m: v for m, v in p.items() if m != "per_case"} for k, p in report["paths"].items()}
    print(json.dumps(summary, indent=2))  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
