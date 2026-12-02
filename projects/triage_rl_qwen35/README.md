# Reinforcement Learning for Defensive Alert Triage with Qwen3.5-9B (Halo `ft-hf`)

**Research question:** Can reinforcement learning help **`Qwen/Qwen3.5-9B`** retrieve better telemetry evidence and catch more real incidents at the same analyst workload?

## Approach

Each episode replays a suspicious cloud sign-in alert over an immutable, per-episode telemetry snapshot with **5 typed read-only investigation tools** (`get_signin_history`, `get_device_record`, `get_approved_changes`, `get_ip_reputation`, `get_mfa_events`) and a fixed tool-call budget (max 6 calls).

The model must return one of three dispositions (`escalate`, `dismiss`, or `request_analyst_review`), a calibrated `risk_score`, and the exact `evidence_id` records retrieved during its investigation.

- **Strict Scenario-Family Holdout:** 6 train families (420 cases), 2 unseen dev families (48 cases), and **4 completely unseen held-out eval families** (80 cases), including expired/wrong-country travel confounders, corporate VPN & mobile CGNAT benign lookalikes, missing/conflicting telemetry requiring `request_analyst_review`, and symmetric untrusted prompt-injection text inside ticket notes/user agents.
- **Anti-Shortcut Audit Gates (`audit_triage.py`):** Refuses to build datasets unless alert-only classification, travel-ticket presence heuristics, injection correlation, unretrieved citation guesses, and split overlap all stay blocked.
- **3-Checkpoint Comparison:**
  1. Released `Qwen/Qwen3.5-9B`
  2. Stage 1: All-linear LoRA SFT on verified short investigations (`configs/sft-qwen3.5-9b-triage-lora.yaml`)
  3. Stage 2:
     - Stage 2a: Fixed-history **I2C-GRPO** (`grpo/offline`, `loss_type: dapo`) on 1× B200 Modal (`configs/i2c-offline-grpo-qwen3.5-9b-triage.yaml`)
     - Stage 2b: Full multi-turn **Async Environmental GRPO** (`AlertTriageEnvironment` + `NativeToolRegistry`) on HF Jobs network group (`configs/env-grpo-qwen3.5-9b-triage.yaml`)

## Local CPU Verification

```bash
python3 projects/triage_rl_qwen35/audit_triage.py
python3 projects/triage_rl_qwen35/test_triage.py -v
python3 projects/triage_rl_qwen35/build_triage_data.py
python3 projects/triage_rl_qwen35/eval_triage.py --eval-data data/triage_rl_qwen35/env_eval.jsonl --dry-run-gold
python3 projects/triage_rl_qwen35/eval_triage.py --eval-data data/triage_rl_qwen35/env_eval.jsonl --dry-run-no-tools
```

## Modal B200 Runbook (Private Volume — Zero Public Exposure)

```bash
# Baseline 3-seed eval of released Qwen/Qwen3.5-9B
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/triage_rl_qwen35/launch_modal.py::eval_triage --model Qwen/Qwen3.5-9B --tag base

# Stage 1 LoRA SFT + eval
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/triage_rl_qwen35/launch_modal.py::train_sft

# Stage 2a I2C-GRPO (fixed-history offline GRPO) + eval
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/triage_rl_qwen35/launch_modal.py::train_i2c_grpo
```
