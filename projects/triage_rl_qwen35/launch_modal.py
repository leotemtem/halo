"""Turnkey Modal B200 launcher for Qwen/Qwen3.5-9B Defensive Alert Triage RL.

Keeps all generated datasets, checkpoints, and eval reports strictly inside your private
Modal Volume `halo-defsec-runs` (nothing is pushed to public Hub unless you explicitly pass
`--hub-model-id`).

Usage:
  # 1. Warmup / GPU + kernel smoke check (0 datasets mounted):
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/triage_rl_qwen35/launch_modal.py::smoke_check

  # 2. 3-seed baseline eval of released Qwen/Qwen3.5-9B:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/triage_rl_qwen35/launch_modal.py::eval_triage --model Qwen/Qwen3.5-9B --tag base

  # 3. Stage 1 LoRA SFT + merge + 3-seed eval:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/triage_rl_qwen35/launch_modal.py::train_sft

  # 4. Stage 2a I2C-GRPO (fixed-history offline GRPO, DAPO loss) + 3-seed eval:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run projects/triage_rl_qwen35/launch_modal.py::train_i2c_grpo
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

GPU_TYPE = os.environ.get("HALO_MODAL_GPU", "B200")
HALO_IMAGE_TAG = "blackwell-1.3.0" if GPU_TYPE.startswith("B") else "hopper-1.3.0"
_LOCAL_PROJECT_DIR = Path(__file__).resolve().parent

app = modal.App("halo-triage-rl-qwen35")

base_image = (
    modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{HALO_IMAGE_TAG}")
    .entrypoint([])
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

# Mount only project code (never local data/ or .jsonl files).
code_image = (
    base_image.add_local_dir(
        str(_LOCAL_PROJECT_DIR),
        remote_path="/workspace/projects/triage_rl_qwen35",
        ignore=["__pycache__", "*.pyc", "*.jsonl"],
    )
    if modal.is_local()
    else base_image
)

volume = modal.Volume.from_name("halo-defsec-runs", create_if_missing=True, version=2)


def _prep_and_build_private_data() -> None:
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "data/triage_rl_qwen35", "reports/triage"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    ws_data = Path("/workspace/data")
    ws_data.mkdir(parents=True, exist_ok=True)
    link = ws_data / "triage_rl_qwen35"
    if not link.exists():
        link.symlink_to("/mnt/halo/data/triage_rl_qwen35")

    subprocess.run(
        [
            "python3",
            "projects/triage_rl_qwen35/build_triage_data.py",
            "--out-dir",
            "/mnt/halo/data/triage_rl_qwen35",
        ],
        cwd="/workspace",
        check=True,
    )


@app.function(
    image=base_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=30 * 60,
)
def smoke_check(model_id: str = "Qwen/Qwen3.5-9B") -> dict:
    import json
    import time

    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    for subdir in ("hf", "hf/datasets", "tmp"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    cfg = AutoConfig.from_pretrained(model_id)
    if getattr(cfg, "model_type", "") in ("qwen3_5", "qwen3_5_moe"):
        from transformers import AutoModelForImageTextToText

        model_cls = AutoModelForImageTextToText
    else:
        model_cls = AutoModelForCausalLM

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = model_cls.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Reply with the single word: READY"}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(next(model.parameters()).device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    reply = tokenizer.decode(out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
    volume.commit()
    res = {
        "status": "ok",
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "sample_reply": reply,
        "elapsed_seconds": round(time.monotonic() - t0, 2),
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


@app.function(
    image=code_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def eval_triage(
    model: str = "Qwen/Qwen3.5-9B",
    tag: str = "base",
    batch_size: int = 8,
    seeds: str = "42,43,44",
    enable_thinking: bool = False,
) -> dict:
    import json

    _prep_and_build_private_data()
    out_path = f"/mnt/halo/reports/triage/eval_{tag}.json"
    cmd = [
        "python3",
        "projects/triage_rl_qwen35/eval_triage.py",
        "--model",
        model,
        "--eval-data",
        "/mnt/halo/data/triage_rl_qwen35/env_eval.jsonl",
        "--seeds",
        seeds,
        "--batch-size",
        str(batch_size),
        "--out",
        out_path,
    ]
    if enable_thinking:
        cmd.append("--enable-thinking")
    subprocess.run(cmd, cwd="/workspace", check=True)
    volume.commit()
    return json.loads(Path(out_path).read_text(encoding="utf-8"))


@app.function(
    image=code_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_sft(seed: int = 42, hub_model_id: str = "") -> dict:
    import json

    _prep_and_build_private_data()
    sft_out = f"/mnt/halo/checkpoints/sft-qwen3.5-9b-triage-lora-s{seed}"
    merged_out = f"/mnt/halo/checkpoints/sft-qwen3.5-9b-triage-merged-s{seed}"

    cmd = [
        "python3",
        "scripts/training/sft.py",
        "projects/triage_rl_qwen35/configs/sft-qwen3.5-9b-triage-lora.yaml",
        f"--output_dir={sft_out}",
        f"--seed={seed}",
        "--report_to=none",
    ]
    if hub_model_id:
        cmd.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}"])
    subprocess.run(cmd, cwd="/workspace", check=True)
    subprocess.run(
        [
            "python3",
            "scripts/after_training/merge_peft_adapters.py",
            f"--adapter_path={sft_out}",
            f"--output_dir={merged_out}",
        ],
        cwd="/workspace",
        check=True,
    )
    volume.commit()

    report_path = f"/mnt/halo/reports/triage/eval_sft_s{seed}.json"
    subprocess.run(
        [
            "python3",
            "projects/triage_rl_qwen35/eval_triage.py",
            "--model",
            merged_out,
            "--eval-data",
            "/mnt/halo/data/triage_rl_qwen35/env_eval.jsonl",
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


@app.function(
    image=code_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_i2c_grpo(sft_seed: int = 42, grpo_seed: int = 42, hub_model_id: str = "") -> dict:
    import json

    _prep_and_build_private_data()
    sft_merged = f"/mnt/halo/checkpoints/sft-qwen3.5-9b-triage-merged-s{sft_seed}"
    grpo_out = f"/mnt/halo/checkpoints/i2c-grpo-qwen3.5-9b-triage-lora-s{grpo_seed}"

    cmd = [
        "python3",
        "scripts/training/grpo/offline.py",
        "projects/triage_rl_qwen35/configs/i2c-offline-grpo-qwen3.5-9b-triage.yaml",
        f"--model_name_or_path={sft_merged}",
        f"--output_dir={grpo_out}",
        f"--seed={grpo_seed}",
        "--report_to=none",
    ]
    if hub_model_id:
        cmd.extend(["--push_to_hub=true", f"--hub_model_id={hub_model_id}"])
    subprocess.run(cmd, cwd="/workspace", check=True)
    volume.commit()

    report_path = f"/mnt/halo/reports/triage/eval_i2c_grpo_s{grpo_seed}.json"
    subprocess.run(
        [
            "python3",
            "projects/triage_rl_qwen35/eval_triage.py",
            "--model",
            grpo_out,
            "--eval-data",
            "/mnt/halo/data/triage_rl_qwen35/env_eval.jsonl",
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
