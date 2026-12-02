# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3.5-9B`
- Category (optimization tracks): n/a (post-training track)
- Reference row (optimization tracks): n/a
- Best-use tracks: TBD (`modal`, `baseten`, `lovable`, etc. — will list every platform used before `final_review: true`)
- Team lead: `@leotemtem`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-train `Qwen/Qwen3.5-9B` with Halo to perform multi-turn defensive cloud sign-in alert triage using five read-only telemetry tools (`get_signin_history`, `get_device_record`, `get_approved_changes`, `get_ip_reputation`, `get_mfa_events`) under a fixed tool-call budget. Starting from the released checkpoint, we compare three stages on the same unseen scenario families: released `Qwen/Qwen3.5-9B`, Stage-1 all-linear LoRA SFT on verified investigations, and Stage-2 GRPO (fixed-history I2C-GRPO warm-up followed by multi-turn `AlertTriageEnvironment` GRPO). The private deterministic grader rewards accurate dispositions (`escalate`, `dismiss`, `request_analyst_review`) only when backed by retrieved sufficient evidence IDs, penalizes false dismissals, invented citations, and duplicate tool calls, and tracks incident recall at controlled analyst workload.

## Result

_Work in progress — 3-seed Base vs SFT vs SFT+GRPO numbers on the 80 held-out unseen scenario-family episodes will be populated here and in `competition/submission.yaml` once B200/H200 runs complete._

## How to reproduce

```bash
python3 projects/triage_rl_qwen35/build_triage_data.py
python3 projects/triage_rl_qwen35/eval_triage.py --model Qwen/Qwen3.5-9B --eval-data data/triage_rl_qwen35/env_eval.jsonl --seeds 42,43,44 --batch-size 8
```

## What it builds on

- Base model: `Qwen/Qwen3.5-9B`
- Training framework: `whitecircle/halo` (`competition` branch)
- Methodology inspired by Minerva (deterministic threat-intel verification), I2C-GRPO (fixed-history next-action pre-scoring), and OpenSec (analyst workload & false-positive accounting).

## Limits

- Strictly defensive, read-only sign-in alert triage over replayed snapshots; no remediation or offensive actions are executed.
- Pilot focuses on cloud identity / suspicious sign-in families (6 train, 2 dev, 4 held-out eval); expanding to endpoint EDR or cloud IAM policy alerts is left for future work.

## Acknowledgment

- Rules read and accepted by: `@leotemtem`, 2026-12-01
