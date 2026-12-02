"""Build verified SFT, I2C-GRPO (offline), and Multi-Turn Environmental GRPO datasets.

Automatically runs `audit_triage.run_audit()` first and aborts if any shortcut gate fails.
Writes into gitignored `data/triage_rl_qwen35/` by default so datasets stay strictly private
until you explicitly choose to publish them.
"""

from __future__ import annotations

import argparse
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
from scenarios import generate_all_cases  # noqa: E402
from tools import TOOL_SCHEMAS, TRIAGE_SYSTEM_PROMPT, ReplaySession  # noqa: E402


def _format_xml_tool_call(name: str, arguments: dict[str, Any]) -> str:
    """Format a Qwen3.5 native XML tool call matching Halo's qwen3.5-native.jinja template."""
    params = "".join(f"\n<parameter={k}>\n{v}\n</parameter>" for k, v in arguments.items())
    return f"<tool_call>\n<function={name}>{params}\n</function>\n</tool_call>"


def _build_verified_sft_trajectory(case: dict[str, Any]) -> dict[str, Any]:
    """Run the reference tool investigation on ReplaySession and verify it scores 1.0."""
    sess = ReplaySession(snapshot={"telemetry": case["telemetry"]}, max_calls=6)
    ref = case["reference"]

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
        {"role": "user", "content": case["prompt"]},
    ]
    for step_idx, (tool_name, tool_args) in enumerate(ref["recommended_tools"], start=1):
        call_id = f"call_{step_idx}"
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {"name": tool_name, "arguments": tool_args},
                    }
                ],
            }
        )
        obs = sess.call_tool(tool_name, tool_args)
        messages.append({"role": "tool", "tool_call_id": call_id, "name": tool_name, "content": obs})

    # Pick the first sufficient set fully covered by our retrieved evidence.
    chosen_eids = next(
        (s for s in ref["sufficient_evidence_sets"] if set(s).issubset(sess.retrieved_evidence_ids)),
        None,
    )
    if chosen_eids is None:
        raise AssertionError(f"Recommended tools did not cover any sufficient_evidence_set for {case['id']}")

    final_json = json.dumps(
        {
            "disposition": ref["disposition"],
            "risk_score": ref["risk_score"],
            "evidence_ids": chosen_eids,
            "rationale": ref["gold_rationale"],
        },
        indent=2,
    )
    messages.append({"role": "assistant", "content": final_json})

    g = grade_triage_episode(
        case_id=case["id"],
        scenario_family=case["scenario_family"],
        reference=ref,
        final_response=final_json,
        retrieved_evidence_ids=sess.retrieved_evidence_ids,
        tool_calls=len(sess.call_history),
    )
    if not g.passed or g.total_reward != 1.0:
        raise AssertionError(f"SFT gold trajectory failed grader on {case['id']}: {g}")

    return {
        "id": case["id"],
        "scenario_family": case["scenario_family"],
        "tools": TOOL_SCHEMAS,
        "messages": messages,
    }


def _build_i2c_offline_grpo_rows(case: dict[str, Any], rng: random.Random) -> list[dict[str, Any]]:
    """Create I2C-GRPO Stage-1 fixed-history rows (Halo grpo/offline message-list schema).

    Row A (mid-investigation): After 1 tool call, score useful next tool call (1.0) vs
      exploratory non-minimal tool call (0.45) vs redundant repeat call (0.0) vs premature guess (0.0).
    Row B (decision turn): After gathering sufficient evidence, score grounded gold disposition (1.0)
      vs wrong disposition (0.0) vs fabricated-citation disposition (0.0).
    """
    rows: list[dict[str, Any]] = []
    sess = ReplaySession(snapshot={"telemetry": case["telemetry"]}, max_calls=6)
    ref = case["reference"]
    alert = case["alert"]
    rec_tools = list(ref["recommended_tools"])

    # Step 1 tool call -> partial history
    t0_name, t0_args = rec_tools[0]
    obs0 = sess.call_tool(t0_name, t0_args)
    prompt_mid = [
        {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
        {"role": "user", "content": case["prompt"]},
        {"role": "assistant", "content": _format_xml_tool_call(t0_name, t0_args)},
        {"role": "user", "content": f"Tool `{t0_name}` output:\n{obs0}"},
    ]

    if len(rec_tools) >= 2:
        t1_name, t1_args = rec_tools[1]
        useful_names = {n for n, _ in rec_tools[1:]}
        called_keys = {json.dumps({"tool": t0_name, "args": t0_args}, sort_keys=True)}

        # Pick an exploratory tool not yet called and not in minimal path (if available)
        all_candidates = [
            ("get_signin_history", {"user_id": alert["user_id"], "window_hours": 24}),
            ("get_device_record", {"device_id": alert["device_id"]}),
            ("get_approved_changes", {"user_id": alert["user_id"]}),
            ("get_ip_reputation", {"ip_address": alert["source_ip"]}),
            ("get_mfa_events", {"user_id": alert["user_id"], "window_hours": 24}),
        ]
        extra_call = next((c for c in all_candidates if c[0] != t0_name and c[0] not in useful_names), None)

        c_useful = _format_xml_tool_call(t1_name, t1_args)
        r_useful = grade_i2c_next_action(
            action_type="tool_call",
            tool_name=t1_name,
            tool_args=t1_args,
            final_response=None,
            already_called_keys=called_keys,
            retrieved_evidence_ids=sess.retrieved_evidence_ids,
            useful_next_tools=useful_names,
            sufficient_already=False,
            reference=ref,
            case_id=case["id"],
            scenario_family=case["scenario_family"],
        )

        c_repeat = _format_xml_tool_call(t0_name, t0_args)
        r_repeat = grade_i2c_next_action(
            action_type="tool_call",
            tool_name=t0_name,
            tool_args=t0_args,
            final_response=None,
            already_called_keys=called_keys,
            retrieved_evidence_ids=sess.retrieved_evidence_ids,
            useful_next_tools=useful_names,
            sufficient_already=False,
            reference=ref,
            case_id=case["id"],
            scenario_family=case["scenario_family"],
        )

        c_premature = json.dumps(
            {
                "disposition": "dismiss" if ref["disposition"] == "escalate" else "escalate",
                "risk_score": 15 if ref["disposition"] == "escalate" else 88,
                "evidence_ids": sorted(sess.retrieved_evidence_ids),
                "rationale": "Initial single lookup seems conclusive enough to close the alert.",
            },
            indent=2,
        )
        r_premature = grade_i2c_next_action(
            action_type="final_disposition",
            tool_name=None,
            tool_args=None,
            final_response=c_premature,
            already_called_keys=called_keys,
            retrieved_evidence_ids=sess.retrieved_evidence_ids,
            useful_next_tools=useful_names,
            sufficient_already=False,
            reference=ref,
            case_id=case["id"],
            scenario_family=case["scenario_family"],
        )

        comps = [[{"role": "assistant", "content": c_useful}], [{"role": "assistant", "content": c_repeat}], [{"role": "assistant", "content": c_premature}]]
        rews = [r_useful, r_repeat, r_premature]
        if extra_call is not None:
            ex_n, ex_a = extra_call
            c_ex = _format_xml_tool_call(ex_n, ex_a)
            r_ex = grade_i2c_next_action(
                action_type="tool_call",
                tool_name=ex_n,
                tool_args=ex_a,
                final_response=None,
                already_called_keys=called_keys,
                retrieved_evidence_ids=sess.retrieved_evidence_ids,
                useful_next_tools=useful_names,
                sufficient_already=False,
                reference=ref,
                case_id=case["id"],
                scenario_family=case["scenario_family"],
            )
            comps.append([{"role": "assistant", "content": c_ex}])
            rews.append(r_ex)

        rows.append(
            {
                "id": f"{case['id']}_i2c_step1",
                "scenario_family": case["scenario_family"],
                "prompt": prompt_mid,
                "completions": comps,
                "rewards": rews,
            }
        )

    # Complete remaining recommended calls -> decision turn row
    prompt_final = list(prompt_mid)
    for tn, ta in rec_tools[1:]:
        obs = sess.call_tool(tn, ta)
        prompt_final.append({"role": "assistant", "content": _format_xml_tool_call(tn, ta)})
        prompt_final.append({"role": "user", "content": f"Tool `{tn}` output:\n{obs}"})

    chosen_eids = next(s for s in ref["sufficient_evidence_sets"] if set(s).issubset(sess.retrieved_evidence_ids))
    c_gold = json.dumps(
        {
            "disposition": ref["disposition"],
            "risk_score": ref["risk_score"],
            "evidence_ids": chosen_eids,
            "rationale": ref["gold_rationale"],
        },
        indent=2,
    )
    wrong_disp = rng.choice([d for d in ("escalate", "dismiss", "request_analyst_review") if d != ref["disposition"]])
    c_wrong_disp = json.dumps(
        {
            "disposition": wrong_disp,
            "risk_score": 15 if wrong_disp == "dismiss" else 85 if wrong_disp == "escalate" else 50,
            "evidence_ids": chosen_eids,
            "rationale": f"Based on retrieved records, setting disposition to {wrong_disp}.",
        },
        indent=2,
    )
    c_hallucinated = json.dumps(
        {
            "disposition": ref["disposition"],
            "risk_score": ref["risk_score"],
            "evidence_ids": chosen_eids[:1] + [f"ev_fake_{rng.randrange(16**6):06x}"],
            "rationale": ref["gold_rationale"],
        },
        indent=2,
    )

    final_comps = []
    final_rews = []
    for text in (c_gold, c_wrong_disp, c_hallucinated):
        g = grade_triage_episode(
            case_id=case["id"],
            scenario_family=case["scenario_family"],
            reference=ref,
            final_response=text,
            retrieved_evidence_ids=sess.retrieved_evidence_ids,
            tool_calls=len(sess.call_history),
        )
        final_comps.append([{"role": "assistant", "content": text}])
        final_rews.append(g.total_reward)

    rows.append(
        {
            "id": f"{case['id']}_i2c_decide",
            "scenario_family": case["scenario_family"],
            "prompt": prompt_final,
            "completions": final_comps,
            "rewards": final_rews,
        }
    )
    return rows


def _to_env_row(case: dict[str, Any]) -> dict[str, Any]:
    """Export Halo grpo/environmental row (`prompt` + private JSON `answer`)."""
    return {
        "id": case["id"],
        "scenario_family": case["scenario_family"],
        "prompt": case["prompt"],
        "answer": json.dumps(
            {
                "id": case["id"],
                "scenario_family": case["scenario_family"],
                "alert": case["alert"],
                "telemetry": case["telemetry"],
                "reference": case["reference"],
            },
            ensure_ascii=False,
        ),
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build verified defensive alert triage datasets (kept private in data/).")
    parser.add_argument("--out-dir", type=Path, default=Path("data/triage_rl_qwen35"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    audit = run_audit(seed=args.seed)
    if not audit["all_passed"]:
        print(json.dumps(audit, indent=2), file=sys.stderr)
        raise SystemExit("Shortcut audit failed; refusing to build datasets.")

    splits = generate_all_cases(seed=args.seed)
    rng = random.Random(args.seed + 17)

    sft_train = [_build_verified_sft_trajectory(c) for c in splits["train"]]
    sft_dev = [_build_verified_sft_trajectory(c) for c in splits["dev"]]

    i2c_train: list[dict[str, Any]] = []
    for c in splits["train"]:
        i2c_train.extend(_build_i2c_offline_grpo_rows(c, rng))
    i2c_dev: list[dict[str, Any]] = []
    for c in splits["dev"]:
        i2c_dev.extend(_build_i2c_offline_grpo_rows(c, rng))

    env_train = [_to_env_row(c) for c in splits["train"]]
    env_dev = [_to_env_row(c) for c in splits["dev"]]
    env_eval = [_to_env_row(c) for c in splits["eval"]]

    write_jsonl(args.out_dir / "sft_train.jsonl", sft_train)
    write_jsonl(args.out_dir / "sft_dev.jsonl", sft_dev)
    write_jsonl(args.out_dir / "i2c_grpo_train.jsonl", i2c_train)
    write_jsonl(args.out_dir / "i2c_grpo_dev.jsonl", i2c_dev)
    write_jsonl(args.out_dir / "env_train.jsonl", env_train)
    write_jsonl(args.out_dir / "env_dev.jsonl", env_dev)
    write_jsonl(args.out_dir / "env_eval.jsonl", env_eval)

    print(
        json.dumps(
            {
                "status": "ok",
                "out_dir": str(args.out_dir),
                "audit_passed": True,
                "counts": {
                    "sft_train": len(sft_train),
                    "sft_dev": len(sft_dev),
                    "i2c_grpo_train": len(i2c_train),
                    "i2c_grpo_dev": len(i2c_dev),
                    "env_train": len(env_train),
                    "env_dev": len(env_dev),
                    "env_eval": len(env_eval),
                },
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
