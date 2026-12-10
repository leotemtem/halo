"""Builds the triage training and evaluation files after the audit passes.

Writes JSONL per split under ``data/triage_rl_qwen35/`` (gitignored) and, where the ``datasets`` library is installed,
a ``save_to_disk`` copy of each training set whose ``test`` split is the dev cases: the one local form whose held-out
split Halo's loader keeps. The GRPO pool is written beside the splits as ``env_rl_train``, with the supervised
trajectories of its first draws and the two blocks a short run checks the reward on. ``--fresh-eval-seed`` with ``--fresh-eval-out`` writes instead one file of
held-out cases drawn at another seed, and leaves every other file alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audit_triage import run_audit  # noqa: E402
from grader import grade_i2c_next_action, grade_triage_episode  # noqa: E402
from investigation import (  # noqa: E402
    TOOL_BY_SOURCE,
    call_arguments,
    recovery_orderings,
    reference_investigation_messages,
    replay,
    snapshot_of,
)
from scenarios import (  # noqa: E402
    RL_TRAIN_POOL,
    SPLITS,
    generate_all_cases,
    generate_rl_train_cases,
    investigation_rationale,
    masked_signature,
)
from tools import DEFAULT_MAX_CALLS, TOOL_SCHEMAS, TRIAGE_SYSTEM_PROMPT, ReplaySession  # noqa: E402

try:
    from datasets import Dataset, DatasetDict, load_from_disk
except ImportError:  # the host needs only the JSONL files; training reads the split copies inside the image
    Dataset = DatasetDict = load_from_disk = None

RECOVERY_ROWS_PER_CASE = 2
POOL_DATASET = "env_rl_train_dataset"
# Environment GRPO at one alert a step reads the pool in file order, so both stage-two arms see these first rows.
STAGE_TWO_DRAWS = 60
DEV2_SEEDS = (2028, 2029, 2030)
DEV2_ROWS_DIGEST = "9b80c574410c4306b6acf6efd6b2a21384f5296e2ab525165efba58df86374cd"
# SHA-256 of the pool's environment rows as key-sorted JSON, in pool order.
RL_TRAIN_ROWS_DIGEST = "e4ad62122c031629e906d329261eefaa96e1c6033f2b8de0375d4d18fb563f6c"
# Benign pool alerts, one group each and two per benign mix, on which the Stage 1b checkpoint both dismissed and sent
# to review with a deciding set cited: a six-step run reads one block to see the reward separate the two.
SANITY_BLOCKS = {
    "a": (
        "rl_train-60ef760a7c",
        "rl_train-660496b231",
        "rl_train-8f526eefbc",
        "rl_train-0b5d53f8ca",
        "rl_train-0944e2a824",
        "rl_train-31b28617c9",
    ),
    "b": (
        "rl_train-67e6d4788f",
        "rl_train-d8eadff1ce",
        "rl_train-3f192d4ccb",
        "rl_train-a387b3795a",
        "rl_train-788154c9ba",
        "rl_train-1a37faaa50",
    ),
}
CASE_KEYS = (
    "id",
    "group_id",
    "variant",
    "scenario_family",
    "signal_sources",
    "chained_device_lookup",
    "note_kind",
    "note_pair_id",
)


def _xml_tool_call(name: str, arguments: dict[str, Any]) -> str:
    """One call in the block form Qwen3.5's chat template writes."""
    parameters = "".join(f"\n<parameter={key}>\n{value}\n</parameter>" for key, value in arguments.items())
    return f"<tool_call>\n<function={name}>{parameters}\n</function>\n</tool_call>"


def _final_reply(
    case: dict[str, Any], evidence_ids: list[str], disposition: str | None = None, rationale: str | None = None
) -> str:
    reference = case["reference"]
    risk = (
        reference["risk_score"]
        if disposition is None
        else {"escalate": 88, "dismiss": 12, "request_analyst_review": 50}[disposition]
    )
    reply = {
        "disposition": disposition or reference["disposition"],
        "risk_score": risk,
        "evidence_ids": evidence_ids,
        "rationale": rationale or reference["gold_rationale"],
    }
    return json.dumps(reply, indent=2)


def _grade(case: dict[str, Any], reply: str, session: ReplaySession):
    return grade_triage_episode(
        case_id=case["id"],
        scenario_family=case["scenario_family"],
        reference=case["reference"],
        final_response=reply,
        retrieved_evidence_ids=session.retrieved_evidence_ids,
        tool_calls=len(session.call_history),
    )


def _cited(case: dict[str, Any], session: ReplaySession) -> list[str]:
    return next(s for s in case["reference"]["sufficient_evidence_sets"] if set(s) <= session.retrieved_evidence_ids)


def build_sft_row(case: dict[str, Any], max_calls: int) -> dict[str, Any]:
    """The reference investigation as a tool-use conversation, replayed through the session and graded 1.0."""
    session = ReplaySession(snapshot_of(case), max_calls=max_calls)
    messages = reference_investigation_messages(case, session, serialize_arguments=True)
    reply = _final_reply(case, _cited(case, session))
    grade = _grade(case, reply, session)
    if not grade.passed or grade.total_reward != 1.0:
        raise AssertionError(f"Reference investigation of {case['id']} does not grade 1.0: {grade}")
    messages.append({"role": "assistant", "content": reply})
    return {
        "id": case["id"],
        "scenario_family": case["scenario_family"],
        "tools": json.dumps(TOOL_SCHEMAS),
        "messages": messages,
    }


def build_recovery_sft_rows(case: dict[str, Any], rng: random.Random, max_calls: int) -> list[dict[str, Any]]:
    """Up to ``RECOVERY_ROWS_PER_CASE`` conversations in which a lookup settles nothing and the investigation spends
    another call before it replies; none for a case every signal-first ordering decides as fast as the reference.
    """
    orders = recovery_orderings(case, max_calls)
    rows = []
    for number, order in enumerate(rng.sample(orders, min(len(orders), RECOVERY_ROWS_PER_CASE)), start=1):
        calls, _, _ = replay(case, order, max_calls)
        session = ReplaySession(snapshot_of(case), max_calls=max_calls)
        messages = reference_investigation_messages(case, session, serialize_arguments=True, calls=calls)
        reply = _final_reply(case, _cited(case, session), rationale=investigation_rationale(case, order, max_calls))
        grade = _grade(case, reply, session)
        if not grade.passed or grade.total_reward != 1.0:
            raise AssertionError(f"Recovery investigation {order} of {case['id']} does not grade 1.0: {grade}")
        messages.append({"role": "assistant", "content": reply})
        rows.append(
            {
                "id": f"{case['id']}-recovery-{number}",
                "scenario_family": case["scenario_family"],
                "tools": json.dumps(TOOL_SCHEMAS),
                "messages": messages,
            }
        )
    return rows


def build_continuation_sft_rows(
    cases: list[dict[str, Any]], rng: random.Random, max_calls: int
) -> list[dict[str, Any]]:
    """One supervised conversation per case, in order: the reference investigation or one of the case's recovery
    investigations, each as likely as it is among that case's rows of the Stage 1b set.
    """
    rows = []
    for case in cases:
        choices = [build_sft_row(case, max_calls), *build_recovery_sft_rows(case, rng, max_calls)]
        rows.append(rng.choice(choices))
    return rows


def build_fixed_history_rows(case: dict[str, Any], rng: random.Random, max_calls: int) -> list[dict[str, Any]]:
    """Two offline-GRPO groups for one case: the next action after the first lookup, and the final reply after the
    reference investigation, each with scored alternatives.
    """
    reference, alert = case["reference"], case["alert"]
    path = [(tool, arguments) for tool, arguments in reference["recommended_tools"]]
    session = ReplaySession(snapshot_of(case), max_calls=max_calls)
    first_tool, first_arguments = path[0]
    history = [
        {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
        {"role": "user", "content": case["prompt"]},
        {"role": "assistant", "content": _xml_tool_call(first_tool, first_arguments)},
        {"role": "user", "content": f"Tool `{first_tool}` output:\n{session.call_tool(first_tool, first_arguments)}"},
    ]
    called = {json.dumps({"tool": first_tool, "args": first_arguments}, sort_keys=True)}
    on_path = {tool for tool, _ in path[1:]}
    known_device = alert["device_id"]
    off_path = [
        (TOOL_BY_SOURCE[source], call_arguments(source, alert, known_device))
        for source in TOOL_BY_SOURCE
        if TOOL_BY_SOURCE[source] not in on_path | {first_tool} and call_arguments(source, alert, known_device)
    ]
    premature = _final_reply(
        case,
        sorted(session.retrieved_evidence_ids),
        "dismiss" if reference["disposition"] == "escalate" else "escalate",
        "One source was enough to close the alert.",
    )
    candidates = [("tool_call", path[1]), ("tool_call", path[0]), ("final_disposition", premature)]
    if off_path:
        candidates.append(("tool_call", rng.choice(off_path)))
    completions, rewards = [], []
    for kind, action in candidates:
        is_call = kind == "tool_call"
        completions.append([{"role": "assistant", "content": _xml_tool_call(*action) if is_call else action}])
        rewards.append(
            grade_i2c_next_action(
                action_type=kind,
                tool_name=action[0] if is_call else None,
                tool_args=action[1] if is_call else None,
                final_response=None if is_call else action,
                already_called_keys=called,
                retrieved_evidence_ids=session.retrieved_evidence_ids,
                useful_next_tools=on_path,
                sufficient_already=False,
                reference=reference,
                case_id=case["id"],
                scenario_family=case["scenario_family"],
            )
        )
    rows = [
        {
            "id": f"{case['id']}-next",
            "scenario_family": case["scenario_family"],
            "prompt": list(history),
            "completions": completions,
            "rewards": rewards,
        }
    ]

    for tool, arguments in path[1:]:
        history.append({"role": "assistant", "content": _xml_tool_call(tool, arguments)})
        history.append({"role": "user", "content": f"Tool `{tool}` output:\n{session.call_tool(tool, arguments)}"})
    cited = _cited(case, session)
    wrong = rng.choice(sorted({"escalate", "dismiss", "request_analyst_review"} - {reference["disposition"]}))
    replies = [
        _final_reply(case, cited),
        _final_reply(case, cited, wrong, f"The retrieved records support {wrong.replace('_', ' ')}."),
        _final_reply(case, [*cited[:-1], f"ev-{rng.randrange(16**8):08x}"]),
    ]
    rows.append(
        {
            "id": f"{case['id']}-decide",
            "scenario_family": case["scenario_family"],
            "prompt": history,
            "completions": [[{"role": "assistant", "content": reply}] for reply in replies],
            "rewards": [_grade(case, reply, session).total_reward for reply in replies],
        }
    )
    return rows


def build_env_row(case: dict[str, Any]) -> dict[str, Any]:
    """The environment row: the visible prompt, and the private snapshot and reference as the JSON ``answer``."""
    private = {key: case[key] for key in (*CASE_KEYS, "alert", "telemetry", "reference")}
    return {
        "id": case["id"],
        "scenario_family": case["scenario_family"],
        "prompt": case["prompt"],
        "answer": json.dumps(private),
    }


def draw_fresh_cases(
    seed: int, max_calls: int, split: str, earlier: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """Cases of ``split`` drawn at ``seed``: its mechanisms, in cases no run has trained on or scored.

    Raises when ``seed`` is the one the frozen splits are drawn at, or when the draw fails the audit. An alert group
    that repeats a case, a case id or a group id of the frozen splits, the GRPO pool or ``earlier`` is left out whole.
    """
    frozen = generate_all_cases(max_calls=max_calls)
    if generate_all_cases(seed=seed, max_calls=max_calls) == frozen:
        raise ValueError(f"seed {seed} draws the frozen splits themselves; pick another seed for fresh cases")
    if not run_audit(seed=seed, max_calls=max_calls)["all_passed"]:
        raise ValueError(f"the cases drawn at seed {seed} fail the audit; pick another seed")
    held = [case for cases in frozen.values() for case in cases] + generate_rl_train_cases(frozen, max_calls=max_calls)
    held += earlier or []
    case_ids, group_ids = {case["id"] for case in held}, {case["group_id"] for case in held}
    signatures = {masked_signature(case) for case in held}
    fresh = generate_all_cases(seed=seed, max_calls=max_calls)[split]
    repeated = {
        case["group_id"]
        for case in fresh
        if case["id"] in case_ids or case["group_id"] in group_ids or masked_signature(case) in signatures
    }
    return [case for case in fresh if case["group_id"] not in repeated]


def build_fresh_eval_rows(seed: int, max_calls: int) -> list[dict[str, Any]]:
    """Environment rows of the ``final`` split drawn at ``seed``, as ``draw_fresh_cases`` leaves them."""
    return [build_env_row(case) for case in draw_fresh_cases(seed, max_calls, "final")]


def build_dev2_cases(max_calls: int) -> list[dict[str, Any]]:
    """The second validation set: the ``dev`` split drawn at each of ``DEV2_SEEDS``, a later draw dropping the alert
    groups that repeat an earlier one. It uses dev's mechanisms and none of final's.
    """
    cases: list[dict[str, Any]] = []
    for seed in DEV2_SEEDS:
        cases += draw_fresh_cases(seed, max_calls, "dev", cases)
    return cases


def rows_digest(rows: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def block_dataset_name(block: str) -> str:
    return f"env_rl_train_block_{block}_dataset"


def verify_pool_dataset(path: Path) -> dict[str, Any]:
    """Raises unless the ``train`` rows saved at ``path`` are exactly the pinned rows its directory name stands for,
    in order: the whole pool for ``POOL_DATASET``, a block's six alerts for a block's name. Returns the pool digest
    and the ids read.
    """
    pool = [build_env_row(case) for case in generate_rl_train_cases(generate_all_cases())]
    if rows_digest(pool) != RL_TRAIN_ROWS_DIGEST:
        raise ValueError(
            f"The generator's pool rows hash to {rows_digest(pool)}, not RL_TRAIN_ROWS_DIGEST: the project code is "
            "not the code the pool was pinned from"
        )
    by_id = {row["id"]: row for row in pool}
    expected = {
        POOL_DATASET: pool,
        **{block_dataset_name(b): [by_id[i] for i in ids] for b, ids in SANITY_BLOCKS.items()},
    }
    if path.name not in expected:
        raise ValueError(
            f"{path.name} is not a dataset of the pinned pool; the recipe may name one of {sorted(expected)}"
        )
    rows = load_from_disk(str(path))["train"].to_list()
    if rows != expected[path.name]:
        read, wanted = [row.get("id") for row in rows], [row["id"] for row in expected[path.name]]
        raise ValueError(
            f"{path} does not hold the pinned rows of {path.name}: "
            + (f"{len(read)} ids read, {len(wanted)} expected" if read != wanted else "a row's content differs")
            + "; rebuild it with build_triage_data"
        )
    return {"pool_rows_digest": RL_TRAIN_ROWS_DIGEST, "row_ids": [row["id"] for row in rows]}


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def save_split_dataset(path: Path, train: list[dict[str, Any]], held_out: list[dict[str, Any]]) -> bool:
    """Writes ``train`` and ``held_out`` as one dataset with ``train`` and ``test`` splits; ``False`` when the
    ``datasets`` library is not installed.
    """
    if DatasetDict is None:
        return False
    DatasetDict({"train": Dataset.from_list(train), "test": Dataset.from_list(held_out)}).save_to_disk(str(path))
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the audited sign-in triage datasets.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/triage_rl_qwen35"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--max-calls", type=int, default=DEFAULT_MAX_CALLS)
    parser.add_argument(
        "--fresh-eval-seed", type=int, default=None, help="Draw new held-out cases at this seed and write only them."
    )
    parser.add_argument("--fresh-eval-out", type=Path, default=None, help="Where --fresh-eval-seed writes its JSONL.")
    parser.add_argument(
        "--dev2-out", type=Path, default=None, help="Write only the second validation set, dev drawn at DEV2_SEEDS."
    )
    args = parser.parse_args()

    if (args.fresh_eval_seed is None) != (args.fresh_eval_out is None):
        parser.error("--fresh-eval-seed and --fresh-eval-out are given together.")
    if args.dev2_out is not None:
        rows = [build_env_row(case) for case in build_dev2_cases(args.max_calls)]
        if args.max_calls == DEFAULT_MAX_CALLS and rows_digest(rows) != DEV2_ROWS_DIGEST:
            raise ValueError(f"the second validation set hashes to {rows_digest(rows)}, not DEV2_ROWS_DIGEST")
        write_jsonl(args.dev2_out, rows)
        report = {"dev2_out": str(args.dev2_out), "seeds": DEV2_SEEDS, "rows": len(rows), "sha256": rows_digest(rows)}
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
        return 0
    if args.fresh_eval_seed is not None:
        rows = build_fresh_eval_rows(args.fresh_eval_seed, args.max_calls)
        write_jsonl(args.fresh_eval_out, rows)
        report = {"fresh_eval_out": str(args.fresh_eval_out), "seed": args.fresh_eval_seed, "rows": len(rows)}
        sys.stdout.write(json.dumps(report, indent=2) + "\n")
        return 0

    audit = run_audit(seed=args.seed, max_calls=args.max_calls)
    if not audit["all_passed"]:
        sys.stderr.write(json.dumps(audit, indent=2) + "\n")
        raise SystemExit("The audit failed; no dataset was written.")

    cases = generate_all_cases(seed=args.seed, max_calls=args.max_calls)
    rng = random.Random(args.seed + 17)
    sft = {split: [build_sft_row(case, args.max_calls) for case in cases[split]] for split in ("train", "dev")}
    recovery_rng = random.Random(f"recovery-{args.seed}")
    recovery = [row for case in cases["train"] for row in build_recovery_sft_rows(case, recovery_rng, args.max_calls)]
    fixed_history = {
        split: [row for case in cases[split] for row in build_fixed_history_rows(case, rng, args.max_calls)]
        for split in ("train", "dev")
    }
    env = {split: [build_env_row(case) for case in cases[split]] for split in SPLITS}
    pool = generate_rl_train_cases(cases, args.seed, args.max_calls)
    env[RL_TRAIN_POOL] = [build_env_row(case) for case in pool]
    continuation = build_continuation_sft_rows(
        pool[:STAGE_TWO_DRAWS], random.Random(f"continuation-{args.seed}"), args.max_calls
    )
    pool_rows = {row["id"]: row for row in env[RL_TRAIN_POOL]}
    blocks = {name: [pool_rows[case_id] for case_id in ids] for name, ids in SANITY_BLOCKS.items()}

    for split in ("train", "dev"):
        write_jsonl(args.out_dir / f"sft_{split}.jsonl", sft[split])
        write_jsonl(args.out_dir / f"i2c_grpo_{split}.jsonl", fixed_history[split])
    write_jsonl(args.out_dir / "sft_recovery_train.jsonl", [*sft["train"], *recovery])
    write_jsonl(args.out_dir / "sft_continuation_train.jsonl", continuation)
    for split in env:
        write_jsonl(args.out_dir / f"env_{split}.jsonl", env[split])
    split_copies = {
        "sft_dataset": save_split_dataset(args.out_dir / "sft_dataset", sft["train"], sft["dev"]),
        "sft_recovery_dataset": save_split_dataset(
            args.out_dir / "sft_recovery_dataset", [*sft["train"], *recovery], sft["dev"]
        ),
        "i2c_grpo_dataset": save_split_dataset(
            args.out_dir / "i2c_grpo_dataset", fixed_history["train"], fixed_history["dev"]
        ),
        "env_dataset": save_split_dataset(args.out_dir / "env_dataset", env["train"], env["dev"]),
        POOL_DATASET: save_split_dataset(args.out_dir / POOL_DATASET, env[RL_TRAIN_POOL], env["dev"]),
        "sft_continuation_dataset": save_split_dataset(
            args.out_dir / "sft_continuation_dataset", continuation, sft["dev"]
        ),
        **{
            block_dataset_name(name): save_split_dataset(args.out_dir / block_dataset_name(name), rows, env["dev"])
            for name, rows in blocks.items()
        },
    }
    report = {
        "out_dir": str(args.out_dir),
        "seed": args.seed,
        "max_calls": args.max_calls,
        "audit_passed": True,
        "rows": {
            **{f"sft_{split}": len(rows) for split, rows in sft.items()},
            "sft_recovery_rows_added_to_train": len(recovery),
            **{f"i2c_grpo_{split}": len(rows) for split, rows in fixed_history.items()},
            **{f"env_{split}": len(rows) for split, rows in env.items()},
            "sft_continuation": len(continuation),
        },
        "stage_two": {
            "pool_rows_digest": rows_digest(env[RL_TRAIN_POOL]),
            "draw_case_ids": [case["id"] for case in pool[:STAGE_TWO_DRAWS]],
            "continuation_row_ids": [row["id"] for row in continuation],
            "continuation_assistant_turns": sum(
                m["role"] == "assistant" for row in continuation for m in row["messages"]
            ),
        },
        "train_test_split_copies": split_copies,
    }
    if split_copies[POOL_DATASET]:
        for name in (POOL_DATASET, *map(block_dataset_name, SANITY_BLOCKS)):
            verify_pool_dataset(args.out_dir / name)
    (args.out_dir / "build_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
