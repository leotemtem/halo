#!/usr/bin/env bash
# Stage 2: sixty steps of multi-turn GRPO from the Stage 1b checkpoint, against a vLLM rollout server.
#
# This trains Stage 2 only. Stage 1 and Stage 1b are not trained here: their checkpoint is downloaded and checked
# against configs/stage-two-pins.json. Their commands are in this project's README under "Reproducing it".
#
#   ROLLOUT_SERVER_URL=http://<server>:8000 bash projects/triage_rl_qwen35/run_stage_two.sh [seed] [steps] [save every]
#
# With the seed alone it runs 60 steps and saves every 20. The run keeps its last three saves.
#
# Start the server first, in the public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0 image on a second GPU that the
# trainer reaches over the network, with VLLM_SERVER_DEV_MODE=1 (and NCCL_IB_DISABLE=1 NCCL_NET=Socket when the two
# containers share no InfiniBand). It serves the checkpoint this script trains from, under the same path, because the
# trainer names the model by that path in its requests; where the server keeps the files elsewhere, add
# --served-model-name <root>/stage1b/checkpoint. Fetch the checkpoint first:
#   hf download LeoTem/qwen3.5-9b-alert-triage-stage1b --include 'checkpoint/*' --local-dir <root>/stage1b
#   vllm serve <root>/stage1b/checkpoint --port 8000 --dtype auto --weight-transfer-config '{"backend":"nccl"}' \
#     --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-auto-tool-choice \
#     --tool-call-parser qwen3_xml --reasoning-parser qwen3 --enable-prefix-caching \
#     --chat-template <checkout>/jinja-templates/qwen3/qwen3.5-native.jinja
# On one node with two GPUs, give the server and this script different CUDA_VISIBLE_DEVICES. In two containers, set
# NCCL_IB_DISABLE=1 NCCL_NET=Socket on both when they share no InfiniBand, and VLLM_GROUP_HOST on the trainer to a
# name the server can reach it by.
# <root> is $TRIAGE_STAGE_TWO_ROOT, or ${HALO_DATA_ROOT:-/tmp}/triage_stage_two when that is unset, so with neither
# variable set the server serves /tmp/triage_stage_two/stage1b/checkpoint. Everything is written under it, outside
# the repository.
set -euo pipefail

seed="${1:-42}"
steps="${2:-60}"
save_steps="${3:-20}"
project=projects/triage_rl_qwen35
root="${TRIAGE_STAGE_TWO_ROOT:-${HALO_DATA_ROOT:-/tmp}/triage_stage_two}"
parent="${TRIAGE_STAGE_ONE_B:-LeoTem/qwen3.5-9b-alert-triage-stage1b}"
mkdir -p "$root"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

python3 - "$parent" "$root/stage1b" "$project/configs/stage-two-pins.json" <<'PY'
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import snapshot_download

repo, target, pins = sys.argv[1:]
snapshot_download(repo, local_dir=target, allow_patterns=["checkpoint/*"])
for name, expected in json.loads(Path(pins).read_text())["parent_checkpoint"]["files"].items():
    digest = hashlib.sha256()
    with (Path(target) / "checkpoint" / name).open("rb") as handle:
        while chunk := handle.read(1 << 24):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise SystemExit(f"{name} differs from the pinned Stage 1b checkpoint")
PY

python3 "$project/build_triage_data.py" --out-dir "$root/data"
sed "s#^dataset: .*#dataset: $root/data/env_rl_train_dataset#" \
    "$project/configs/env-grpo-qwen3.5-9b-triage.yaml" > "$root/env-grpo.yaml"

# Hopper needs Halo's gated-delta backward fix (b88c7fa6), which is later than this submission's base commit.
# A copy of the halo package with the two fixed files goes first on the path; the checkout is not changed.
python_path="$PWD"
if [ "$(python3 -c 'import torch; print(torch.cuda.get_device_capability()[0])')" = "9" ]; then
    rm -rf "$root/overlay" && mkdir -p "$root/overlay" && cp -R halo "$root/overlay/halo"
    cp "$project/hopper_kernels/"{fla_launch,gated_delta_backward}.py "$root/overlay/halo/kernels/"
    python_path="$root/overlay:$PWD"
fi

PYTHONPATH="$python_path" exec torchrun --nproc_per_node=1 "$project/train_env_grpo.py" "$root/env-grpo.yaml" \
    --model_name_or_path="$root/stage1b/checkpoint" \
    --rollout_server_url="${ROLLOUT_SERVER_URL:-http://localhost:8000}" \
    --rollout_connection_timeout=480 --rollout_actor_budget=4 \
    --max_steps="$steps" --warmup_steps=0 --save_steps="$save_steps" \
    --output_dir="$root/checkpoints/seed-$seed" --seed="$seed" --report_to=none
