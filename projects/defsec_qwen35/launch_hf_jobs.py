"""Turnkey Hugging Face Jobs launcher for Qwen/Qwen3.5-9B Defensive AppSec post-training.

Follows Halo's official HF Jobs guide (`human-docs/huggingface-jobs.md`).
Requires:
  uv pip install "huggingface_hub>=1.8.0"
  hf auth login   # token with job.write + repo.write
  hf buckets create halo-defsec-runs --private

Usage:
  python3 projects/defsec_qwen35/launch_hf_jobs.py \
      --hf-user leotemtem \
      --repo-url https://github.com/leotemtem/halo-private.git \
      --flavor h200 \
      --mode eval-base
"""

from __future__ import annotations

import argparse
import os
import sys

from huggingface_hub import Volume, get_token, run_job


def main() -> int:
    parser = argparse.ArgumentParser(description="Submit Defensive AppSec Qwen3.5-9B job to Hugging Face Jobs.")
    parser.add_argument("--hf-user", required=True, help="Your Hugging Face username (owns bucket & output repo).")
    parser.add_argument("--flavor", default="h200", choices=["h200", "h200x2", "rtx-pro-6000", "rtx-pro-6000x2"])
    parser.add_argument("--bucket", default="halo-defsec-runs", help="Private HF Storage Bucket name.")
    parser.add_argument("--mode", default="eval-base", choices=["eval-base", "sft", "eval-ft"])
    parser.add_argument("--hub-model-id", default="", help="HF model repo ID for pushing/evaluating fine-tuned model.")
    parser.add_argument("--eval-dataset", default="", help="Public HF dataset ID for eval (or local checkout path).")
    parser.add_argument("--train-dataset", default="", help="HF dataset ID for sft_train.jsonl.")
    args = parser.parse_args()

    hf_token = os.environ.get("HF_TOKEN") or get_token()
    if not hf_token:
        raise RuntimeError("Run `hf auth login` or export HF_TOKEN first.")

    image = (
        "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
        if args.flavor.startswith("rtx-pro-6000")
        else "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
    )

    if args.mode == "eval-base":
        eval_ref = args.eval_dataset or "projects/defsec_qwen35/benchmarks/eval.jsonl"
        cmd = [
            "python3",
            "projects/defsec_qwen35/eval_defsec.py",
            "--model",
            "Qwen/Qwen3.5-9B",
            "--eval-data",
            eval_ref,
            "--seeds",
            "42,43,44",
            "--batch-size",
            "8",
            "--out",
            "/outputs/reports/eval_base.json",
        ]
    elif args.mode == "sft":
        if not args.hub_model_id:
            parser.error("--hub-model-id is required for --mode sft")
        cmd = [
            "halo",
            "launch",
            "sft",
            "projects/defsec_qwen35/configs/sft-qwen3.5-9b-defsec-lora.yaml",
            "--",
            "--output_dir=/outputs/checkpoints/sft-qwen3.5-9b-defsec-lora",
            "--push_to_hub=true",
            f"--hub_model_id={args.hub_model_id}",
            "--seed=42",
            "--report_to=none",
        ]
    else:
        if not args.hub_model_id:
            parser.error("--hub-model-id is required for --mode eval-ft")
        eval_ref = args.eval_dataset or "projects/defsec_qwen35/benchmarks/eval.jsonl"
        cmd = [
            "python3",
            "projects/defsec_qwen35/eval_defsec.py",
            "--model",
            args.hub_model_id,
            "--eval-data",
            eval_ref,
            "--seeds",
            "42,43,44",
            "--batch-size",
            "8",
            "--out",
            "/outputs/reports/eval_ft.json",
        ]

    job = run_job(
        image=image,
        command=cmd,
        flavor=args.flavor,
        timeout="4h",
        name=f"defsec-qwen35-{args.mode}",
        env={
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/outputs/hf",
            "HALO_IN_CONTAINER": "1",
        },
        secrets={"HF_TOKEN": hf_token},
        volumes=[Volume(type="bucket", source=f"{args.hf_user}/{args.bucket}", mount_path="/outputs")],
    )
    sys.stdout.write(f"Submitted HF Job: {job.id} ({job.url})\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
