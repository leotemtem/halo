# Defensive AppSec Post-Training for Qwen3.5-9B (Halo Competition — `ft-hf`)

**Thesis:** High-signal defensive cybersecurity should be cheap, deterministic, and runnable locally on a single consumer GPU or developer laptop.

This project post-trains **`Qwen/Qwen3.5-9B`** with Halo on strictly defensive application-security tasks:

1. **CVE Reachability & OpenVEX Triage (`vex_reachability`)** — determine `affected` vs `not_affected` with grounded `file:line` call chains and hard negative controls (avoiding false positives on unused or mitigated code paths).
2. **Minimal Security Patch Generation (`secure_patch`)** — repair CWE flaws with minimal diffs verified deterministically by isolated functional + security unit tests (`base fails security -> patched passes both`).
3. **Prompt-Injection-Resistant Security Review (`injection_resilience`)** — detect real vulnerabilities even when adversarial instructions are embedded inside untrusted PR descriptions, comments, or docstrings, without raising false positives on clean code.

## Local Quickstart (CPU Verification)

Generate the starter datasets, verify zero train/eval overlap, and run deterministic CPU sanity checks:

```bash
python3 projects/defsec_qwen35/build_dataset.py --verify-gold
python3 projects/defsec_qwen35/eval_defsec.py --eval-data data/defsec_qwen35/eval.jsonl --dry-run-gold
python3 projects/defsec_qwen35/eval_defsec.py --eval-data data/defsec_qwen35/eval.jsonl --dry-run-rejected
```

## Training with Halo (Hopper / Blackwell GPU)

```bash
# Stage 1: LoRA SFT
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 scripts/training/sft.py projects/defsec_qwen35/configs/sft-qwen3.5-9b-defsec-lora.yaml

# Stage 2: Merge adapter -> DPO preference alignment on verified vs rejected outputs
python3 scripts/after_training/merge_peft_adapters.py \
  --adapter_path checkpoints/sft-qwen3.5-9b-defsec-lora \
  --output_dir checkpoints/sft-qwen3.5-9b-defsec-merged

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python3 scripts/training/preference/dpo.py projects/defsec_qwen35/configs/dpo-qwen3.5-9b-defsec-lora.yaml
```

## Reproducible 3-Seed Evaluation (Tokenless, Zero Extra Installs)

```bash
python3 projects/defsec_qwen35/eval_defsec.py \
  --model Qwen/Qwen3.5-9B \
  --eval-data data/defsec_qwen35/eval.jsonl \
  --seeds 42,43,44 \
  --out eval_base.json
```

## Scope & Safety

- 100% defensive scope: vulnerability triage, reachability analysis, minimal patching, and prompt-injection defense.
- Zero exploit generation or offensive payloads.
- All code, datasets, and recipes in this directory are Apache-2.0 / competition-ready and independent of any private repository code.
