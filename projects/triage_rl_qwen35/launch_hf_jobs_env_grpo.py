"""Launch read-only triage GRPO in a private Hugging Face Jobs network group.

The input directory in the private bucket contains a merged SFT checkpoint under
`model/`, the triage project under `project/`, `qwen3.5-native.jinja`, and the
two kernel files of Halo commit b88c7fa6 (the Hopper gated-delta backward fix) under `hopper/`,
and the staged commit's hash in `project.revision`. The trainer job checks every one of them against
`configs/stage-two-pins.json` and the launching checkout before it trains.
The trainer saves checkpoints under `runs/<network-group>/` in the bucket.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from build_triage_data import POOL_DATASET, SANITY_BLOCKS, block_dataset_name
from huggingface_hub import HfApi, Volume, get_token

PINS = Path(__file__).resolve().parent / "configs" / "stage-two-pins.json"

TRAINER_SCRIPT = """
inputs=$1
output=$2
steps=$3
seed=$4
save_steps=$5
dataset=$6
input_sums=$7
template_sum=$8
revision=$9
export VLLM_GROUP_HOST="${HF_NETWORK_GROUP_PREFIX}trainer"
rollout_url="http://${HF_NETWORK_GROUP_PREFIX}vllm:8000"
project=projects/triage_rl_qwen35
mkdir -p "$project"
cp -R "$inputs/project/." "$project/"
(cd "$inputs" && sha256sum -c --quiet - <<<"$input_sums")
sha256sum -c --quiet - <<<"$template_sum  jinja-templates/qwen3/qwen3.5-native.jinja"
[ "$(cat "$inputs/project.revision")" = "$revision" ]
cp "$inputs/hopper/"{fla_launch,gated_delta_backward}.py halo/kernels/
python3 "$project/build_triage_data.py" --out-dir data/triage_rl_qwen35
sed -i "s#^dataset: .*#dataset: data/triage_rl_qwen35/$dataset#" "$project/configs/env-grpo-qwen3.5-9b-triage.yaml"
exec torchrun --nproc_per_node=1 "$project/train_env_grpo.py" \
    "$project/configs/env-grpo-qwen3.5-9b-triage.yaml" \
    --model_name_or_path="$inputs/model" --rollout_server_url="$rollout_url" \
    --rollout_connection_timeout=480 --rollout_actor_budget=4 --max_steps="$steps" --warmup_steps=0 \
    --save_steps="$save_steps" --output_dir="$output" --seed="$seed" --report_to=none
"""


def _clean_head() -> str:
    """The checkout's commit; raises on uncommitted changes, which the staged ``project/`` could not match."""
    repo = PINS.parents[3]
    if subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True).stdout:
        raise RuntimeError("Commit the working tree first: the job records the revision its project/ was staged from.")
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-user", required=True, help="HF namespace owning the private bucket.")
    parser.add_argument("--bucket", default="halo-triage-runs")
    parser.add_argument("--inputs", required=True, help="Directory in the bucket containing the pinned inputs.")
    parser.add_argument("--network-group", default=f"halo-triage-{datetime.now(UTC):%Y%m%d-%H%M%S}")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--save-steps", type=int, default=20, help="Optimizer steps between checkpoint saves.")
    parser.add_argument("--timeout", default="2h", help="Time limit for each job, for example 30m or 2h.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--revision", help="Commit the staged project/ came from, when launching outside a git checkout."
    )
    parser.add_argument(
        "--block",
        choices=sorted(SANITY_BLOCKS),
        help="Train one step on each alert of this preselected block, in place of the pool.",
    )
    args = parser.parse_args()
    if args.block and args.steps != len(SANITY_BLOCKS[args.block]):
        parser.error(f"--block {args.block} holds {len(SANITY_BLOCKS[args.block])} alerts: pass that many --steps.")
    if args.steps < 2:
        parser.error("--steps must be at least 2 to exercise synchronization after an update.")
    if args.save_steps < 1:
        parser.error("--save-steps must be positive.")
    input_path = PurePosixPath(args.inputs)
    if input_path.is_absolute() or input_path == PurePosixPath(".") or ".." in input_path.parts:
        parser.error("--inputs must name a directory relative to the bucket root.")

    revision = args.revision or _clean_head()
    pins = json.loads(PINS.read_text(encoding="utf-8"))
    staged = {
        "qwen3.5-native.jinja": pins["chat_template_sha256"],
        **{f"hopper/{name}": digest for name, digest in pins["hopper_kernels"]["files"].items()},
        **{f"model/{name}": digest for name, digest in pins["parent_checkpoint"]["files"].items()},
    }
    input_sums = "".join(f"{digest}  {name}\n" for name, digest in staged.items())

    if not (token := get_token()):
        raise RuntimeError("Hugging Face Jobs requires a credential with access to the private bucket.")
    api = HfApi(token=token)
    bucket_id = f"{args.hf_user}/{args.bucket}"
    if not api.bucket_info(bucket_id).private:
        raise RuntimeError(f"The pilot bucket must be private: {bucket_id}")

    inputs = f"/pilot/{input_path}"
    mount = Volume(type="bucket", source=bucket_id, mount_path="/pilot", read_only=True)
    common = {
        "namespace": args.hf_user,
        "network_group": args.network_group,
        "flavor": "h200",
        "timeout": args.timeout,
        "secrets": {"HF_TOKEN": token},
    }
    transport = {"NCCL_IB_DISABLE": "1", "NCCL_NET": "Socket"}
    server = api.run_job(
        image="public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        command=[
            "vllm",
            "serve",
            f"{inputs}/model",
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
            "qwen3_xml",
            "--reasoning-parser",
            "qwen3",
            "--chat-template",
            f"{inputs}/qwen3.5-native.jinja",
            "--enable-prefix-caching",
        ],
        name=f"{args.network_group}-vllm",
        network_aliases=["vllm"],
        volumes=[mount],
        env={**transport, "VLLM_SERVER_DEV_MODE": "1"},
        **common,
    )
    print(f"vLLM job {server.id} {server.url}", flush=True)  # noqa: T201
    try:
        trainer = api.run_job(
            image="public.ecr.aws/whitecircle/halo:hopper-1.3.0",
            command=[
                "bash",
                "-ec",
                TRAINER_SCRIPT,
                "train",
                inputs,
                f"/outputs/runs/{args.network_group}",
                str(args.steps),
                str(args.seed),
                str(args.save_steps),
                block_dataset_name(args.block) if args.block else POOL_DATASET,
                input_sums,
                pins["chat_template_sha256"],
                revision,
            ],
            name=f"{args.network_group}-trainer",
            network_aliases=["trainer"],
            volumes=[mount, Volume(type="bucket", source=bucket_id, mount_path="/outputs")],
            env={**transport, "PYTHONPATH": "/workspace", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
            **common,
        )
    except Exception:
        api.cancel_job(job_id=server.id, namespace=args.hf_user)
        raise
    print(f"Trainer job {trainer.id} {trainer.url}", flush=True)  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
