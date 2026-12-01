# Submission

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3.5-9B`
- Category (optimization tracks): n/a (post-training track)
- Reference row (optimization tracks): n/a
- Best-use tracks: TBD (will list every partner platform used once compute/data generation completes)
- Team lead: `@leotemtem`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-train `Qwen/Qwen3.5-9B` with Halo (two-stage LoRA SFT + DPO / verifier-filtered preference alignment) to make high-precision defensive cybersecurity cheap, deterministic, and locally runnable on consumer hardware. Base compact models frequently produce noisy vulnerability alerts on unreachable dependencies, generate security patches that break functional tests or leave residual flaws, and follow adversarial prompt injections embedded inside untrusted PR descriptions or code comments. Our strictly defensive training corpus and deterministic zero-network evaluation harness directly target three core AppSec tasks: OpenVEX CVE reachability triage (with hard negative controls), test-verified minimal security patching, and prompt-injection-resistant code security review.

## Result

_Work in progress — baseline vs post-trained 3-seed numbers on `Qwen/Qwen3.5-9B` will be populated here and in `competition/submission.yaml` once GPU runs complete._

## How to reproduce

```bash
python3 projects/defsec_qwen35/eval_defsec.py --model Qwen/Qwen3.5-9B --eval-data projects/defsec_qwen35/benchmarks/eval.jsonl --seeds 42,43,44 --batch-size 8
```

_GPU count, GPU type, and wall-clock minutes will be recorded here after benchmarking._

## What it builds on

- Base model: `Qwen/Qwen3.5-9B`
- Training framework: `whitecircle/halo` (`competition` branch)

## Limits

- Strictly defensive AppSec scope (reachability triage, minimal patching, prompt-injection defense); does not perform exploit generation or offensive security testing.
- Patch verification harness currently executes isolated Python unit + security regression tests; non-Python language patches are scored via structured review/triage unless paired with language-specific test runners.

## Acknowledgment

- Rules read and accepted by: `@leotemtem`, 2026-12-01
