"""Turnkey Modal launcher for Qwen/Qwen3.5-9B Defensive AppSec SFT -> DPO -> 3-seed Eval.

Follows Halo's official Modal integration (`human-docs/modal.md`):
  - Uses Halo's prebuilt ECR image (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on B200,
    or `hopper-1.3.0` on H200/H100)
  - Persists HF caches, datasets, checkpoints, and eval reports on Modal Volume v2
  - Copies `projects/defsec_qwen35` into `/workspace/projects/defsec_qwen35` inside the container

Setup (once):
  uv tool install modal
  modal setup
  modal secret create huggingface-secret HF_TOKEN=hf_...

Run:
  # 1. Baseline 3-seed eval of base Qwen/Qwen3.5-9B:
  modal run projects/defsec_qwen35/launch_modal.py::eval_model --model Qwen/Qwen3.5-9B --tag base

  # 2. Stage 1 LoRA SFT + Stage 2 DPO + push to Hub + 3-seed eval:
  modal run projects/defsec_qwen35/launch_modal.py::train_pipeline --hub-model-id leotemtem/qwen3.5-9b-defsec
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

GPU_TYPE = os.environ.get("HALO_MODAL_GPU", "B200")
HALO_IMAGE_TAG = "blackwell-1.3.0" if GPU_TYPE.startswith("B") else "hopper-1.3.0"

REPO_ROOT = Path(__file__).resolve().parents[2]

app = modal.App("halo-defsec-qwen35")

image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{HALO_IMAGE_TAG}")
    .entrypoint([])
    .add_local_dir(
        str(REPO_ROOT / "projects" / "defsec_qwen35"),
        remote_path="/workspace/projects/defsec_qwen35",
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
            "HALO_IN_CONTAINER": "1",
        }
    )
)

volume = modal.Volume.from_name("halo-defsec-runs", create_if_missing=True, version=2)


def _prep_dirs() -> None:
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "data", "reports"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)


def _build_data() -> None:
    subprocess.run(
        [
            "python3",
            "projects/defsec_qwen35/build_dataset.py",
            "--out-dir",
            "/mnt/halo/data/defsec_qwen35",
            "--eval-copy",
            "/mnt/halo/data/defsec_qwen35/eval.jsonl",
            "--verify-gold",
        ],
        cwd="/workspace",
        check=True,
    )


@app.function(
    image=image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def eval_model(model: str = "Qwen/Qwen3.5-9B", tag: str = "base", batch_size: int = 8) -> dict:
    import json

    _prep_dirs()
    out_path = f"/mnt/halo/reports/eval_{tag}.json"
    subprocess.run(
        [
            "python3",
            "projects/defsec_qwen35/eval_defsec.py",
            "--model",
            model,
            "--eval-data",
            "projects/defsec_qwen35/benchmarks/eval.jsonl",
            "--seeds",
            "42,43,44",
            "--batch-size",
            str(batch_size),
            "--out",
            out_path,
        ],
        cwd="/workspace",
        check=True,
    )
    volume.commit()
    return json.loads(Path(out_path).read_text(encoding="utf-8"))


@app.function(
    image=image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=6 * 3600,
)
def train_pipeline(hub_model_id: str = "", run_dpo: bool = True) -> dict:
    import json

    _prep_dirs()
    _build_data()

    # Symlink /workspace/data/defsec_qwen35 -> /mnt/halo/data/defsec_qwen35 so YAML paths resolve cleanly.
    ws_data = Path("/workspace/data")
    ws_data.mkdir(parents=True, exist_ok=True)
    link = ws_data / "defsec_qwen35"
    if not link.exists():
        link.symlink_to("/mnt/halo/data/defsec_qwen35")

    sft_out = "/mnt/halo/checkpoints/sft-qwen3.5-9b-defsec-lora"
    merged_sft = "/mnt/halo/checkpoints/sft-qwen3.5-9b-defsec-merged"
    dpo_out = "/mnt/halo/checkpoints/dpo-qwen3.5-9b-defsec-lora"

    # Stage 1: LoRA SFT
    subprocess.run(
        [
            "python3",
            "scripts/training/sft.py",
            "projects/defsec_qwen35/configs/sft-qwen3.5-9b-defsec-lora.yaml",
            f"--output_dir={sft_out}",
            "--seed=42",
            "--report_to=none",
        ],
        cwd="/workspace",
        check=True,
    )
    volume.commit()

    final_ckpt = sft_out
    if run_dpo:
        # Merge Stage 1 adapter -> Stage 2 DPO
        subprocess.run(
            [
                "python3",
                "scripts/after_training/merge_peft_adapters.py",
                f"--adapter_path={sft_out}",
                f"--output_dir={merged_sft}",
            ],
            cwd="/workspace",
            check=True,
        )
        dpo_cmd = [
            "python3",
            "scripts/training/preference/dpo.py",
            "projects/defsec_qwen35/configs/dpo-qwen3.5-9b-defsec-lora.yaml",
            f"--model_name_or_path={merged_sft}",
            f"--output_dir={dpo_out}",
            "--seed=42",
            "--report_to=none",
        ]
        if hub_model_id:
            dpo_cmd.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}"])
        subprocess.run(dpo_cmd, cwd="/workspace", check=True)
        volume.commit()
        final_ckpt = dpo_out

    # Evaluate final checkpoint across 3 seeds
    report_path = "/mnt/halo/reports/eval_finetuned.json"
    subprocess.run(
        [
            "python3",
            "projects/defsec_qwen35/eval_defsec.py",
            "--model",
            final_ckpt,
            "--eval-data",
            "projects/defsec_qwen35/benchmarks/eval.jsonl",
            "--seeds",
            "42,43,44",
            "--batch-size",
            "8",
            "--out",
            report_path,
        ],
        cwd="/workspace",
        check=True,
    )
    volume.commit()
    return json.loads(Path(report_path).read_text(encoding="utf-8"))
