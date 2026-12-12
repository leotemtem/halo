#!/usr/bin/env bash
# The analyst stage: one supervised LoRA stage on top of the 60-step GRPO checkpoint, then a merge.
#
# This trains the analyst stage only. The GRPO checkpoint it starts from and the 3,319 training rows are downloaded
# and checked against configs/analyst-stage-pins.json; run_stage_two.sh trains that GRPO checkpoint, and this
# project's README, "Third amendment of 2026-12-11", gives the commands that build the rows from their sources.
#
#   bash projects/triage_rl_qwen35/run_analyst_stage.sh [seed]
#
# One GPU. Everything is written under $TRIAGE_ANALYST_ROOT, or ${HALO_DATA_ROOT:-/tmp}/triage_analyst when that is
# unset, outside the repository; the merged model ends up in <root>/analyst-merged. TRIAGE_ANALYST_PARENT and
# TRIAGE_ANALYST_ROWS name a local copy of the checkpoint folder and of the rows file to use instead of downloading;
# the rows file is checked against the pin either way.
set -euo pipefail

seed="${1:-42}"
project=projects/triage_rl_qwen35
root="${TRIAGE_ANALYST_ROOT:-${HALO_DATA_ROOT:-/tmp}/triage_analyst}"
mkdir -p "$root"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

python3 "$project/build_triage_data.py" --out-dir "$root/data"

PYTHONPATH="$project" python3 - "$root" "$project/configs/analyst-stage-pins.json" <<'PY'
import hashlib, json, os, shutil, sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download
from build_triage_data import save_split_dataset

root, pins = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
parent = os.environ.get("TRIAGE_ANALYST_PARENT")
if parent:
    (root / "grpo").unlink(missing_ok=True)
    (root / "grpo").symlink_to(parent)
else:
    snapshot_download(
        pins["parent"]["repo"], revision=pins["parent"]["revision"], local_dir=root / "grpo", ignore_patterns=["adapter/*"]
    )
rows = os.environ.get("TRIAGE_ANALYST_ROWS") or hf_hub_download(
    pins["rows"]["repo"], pins["rows"]["file"], repo_type="dataset"
)
if hashlib.sha256(Path(rows).read_bytes()).hexdigest() != pins["rows"]["sha256"]:
    raise SystemExit(f"{rows} differs from the pinned training rows")
shutil.copyfile(rows, root / "data" / "multitask3_train.jsonl")
read = lambda path: [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]
save_split_dataset(root / "data" / "multitask3_dataset", read(rows), read(root / "data" / "sft_dev.jsonl"))
PY

sed "s#^dataset: .*#dataset: $root/data/multitask3_dataset#" \
    "$project/analyst/sft-analyst-qwen3.5-9b-lora.yaml" > "$root/analyst.yaml"

# Hopper needs Halo's gated-delta backward fix (b88c7fa6), which is later than this submission's base commit.
# A copy of the halo package with the two fixed files goes first on the path; the checkout is not changed.
python_path="$PWD"
if [ "$(python3 -c 'import torch; print(torch.cuda.get_device_capability()[0])')" = "9" ]; then
    rm -rf "$root/overlay" && mkdir -p "$root/overlay" && cp -R halo "$root/overlay/halo"
    cp "$project/hopper_kernels/"{fla_launch,gated_delta_backward}.py "$root/overlay/halo/kernels/"
    python_path="$root/overlay:$PWD"
fi

adapter="$root/checkpoints/analyst-seed-$seed"
PYTHONPATH="$python_path" python3 scripts/training/sft.py "$root/analyst.yaml" \
    --model_name_or_path="$root/grpo" --output_dir="$adapter" --seed="$seed" --report_to=none

saved="$adapter"
[ -f "$adapter/adapter_config.json" ] || saved="$(ls -d "$adapter"/checkpoint-* | sort -V | tail -1)"
PYTHONPATH="$python_path" exec python3 scripts/after_training/merge_peft_adapters.py \
    --adapter_dir="$saved" --output_dir="$root/analyst-merged"
