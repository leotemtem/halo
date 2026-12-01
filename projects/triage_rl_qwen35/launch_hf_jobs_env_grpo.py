"""Turnkey Hugging Face Jobs network-group launcher for Stage 2b Multi-Turn Environmental GRPO.

Follows Halo's official `human-docs/huggingface-jobs.md#online-grpo-in-a-network-group`:
  - Job 1 (`vllm-0.32.0-1.3.0`, flavor `h200`): serves the Stage-1 merged SFT checkpoint with
    NCCL weight-transfer enabled + Qwen3.5 tool parser & native template.
  - Job 2 (`hopper-1.3.0`, flavor `h200x2`): runs `train_env_grpo.py` with `AlertTriageEnvironment`
    against `http://${HF_NETWORK_GROUP_PREFIX}vllm:8000`.

Requires a fine-grained HF token with `job.write` + `repo.write` and a private HF Storage Bucket.
"""

from __future__ import annotations

import argparse
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch Stage 2b multi-turn AlertTriageEnvironment GRPO on HF Jobs.")
    parser.add_argument("--hf-user", required=True, help="HF username owning bucket & private SFT model.")
    parser.add_argument("--sft-model-id", required=True, help="HF model ID of Stage-1 merged SFT checkpoint.")
    parser.add_argument("--out-model-id", required=True, help="Target HF model ID for the GRPO adapter.")
    parser.add_argument("--bucket", default="halo-triage-runs")
    parser.add_argument("--network-group", default="halo-triage-grpo")
    parser.add_argument("--trainer-flavor", default="h200x2", choices=["h200", "h200x2", "h200x4"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    from huggingface_hub import Volume, get_token, run_job

    hf_token = os.environ.get("HF_TOKEN") or get_token()
    if not hf_token:
        raise RuntimeError("Run `hf auth login` or export HF_TOKEN (with job.write) first.")

    # 1. vLLM Rollout Server Job
    vllm_job = run_job(
        image="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        command=[
            "vllm",
            "serve",
            args.sft_model_id,
            "--port",
            "8000",
            "--dtype",
            "auto",
            "--weight-transfer-config",
            '{"backend":"nccl"}',
            "--return-tokens-as-token-ids",
            "--logprobs-mode",
            "processed_logprobs",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "qwen3_coder",
            "--enable-prefix-caching",
        ],
        flavor="h200",
        timeout="4h",
        name=f"{args.network_group}-vllm",
        env={"VLLM_SERVER_DEV_MODE": "1"},
        secrets={"HF_TOKEN": hf_token},
    )
    print(f"Submitted vLLM server job: {vllm_job.id} ({vllm_job.url})")
    print(
        "Note: Pass --network-group / --network-alias via `hf jobs run` CLI if your huggingface_hub "
        "Python SDK version does not yet expose network_group kwargs; see human-docs/huggingface-jobs.md#L313."
    )

    nproc = 1 if args.trainer_flavor == "h200" else int(args.trainer_flavor.split("x")[1])
    trainer_job = run_job(
        image="public.ecr.aws/whitecircle/halo:hopper-1.3.0",
        command=[
            "bash",
            "-lc",
            (
                f"python3 projects/triage_rl_qwen35/build_triage_data.py --out-dir /outputs/data/triage_rl_qwen35 && "
                f"ln -sfn /outputs/data/triage_rl_qwen35 /workspace/data/triage_rl_qwen35 && "
                f"torchrun --nproc_per_node={nproc} projects/triage_rl_qwen35/train_env_grpo.py "
                f"projects/triage_rl_qwen35/configs/env-grpo-qwen3.5-9b-triage.yaml "
                f"--model_name_or_path={args.sft_model_id} "
                f"--rollout_server_url=http://${{HF_NETWORK_GROUP_PREFIX}}vllm:8000 "
                f"--output_dir=/outputs/checkpoints/env-grpo-s{args.seed} "
                f"--seed={args.seed} "
                f"--push_to_hub=true --hub_model_id={args.out_model_id} --report_to=none"
            ),
        ],
        flavor=args.trainer_flavor,
        timeout="4h",
        name=f"{args.network_group}-trainer",
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": "/outputs/hf"},
        secrets={"HF_TOKEN": hf_token},
        volumes=[Volume(type="bucket", source=f"{args.hf_user}/{args.bucket}", mount_path="/outputs")],
    )
    print(f"Submitted Trainer job: {trainer_job.id} ({trainer_job.url})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
