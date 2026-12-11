"""Modal launcher for the decision-mode experiment. It adds one function to the app of ``launch_modal.py`` and
changes nothing there:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach projects/triage_rl_qwen35/launch_modal_decision.py::decide \
      --model /mnt/halo/checkpoints/env-grpo-s42-stage2-60-merged --tag candidate
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import modal

for directory in (str(Path(__file__).resolve().parent), "/workspace/projects/triage_rl_qwen35"):
    if directory not in sys.path:
        sys.path.insert(0, directory)

from launch_modal import (  # noqa: E402
    CHAT_TEMPLATE,
    EVAL_BATCH_SIZE,
    GPU_TYPE,
    _merge_adapter,
    _prep_and_build_private_data,
    _saved_adapter_dir,
    app,
    code_image,
    volume,
)


@app.function(
    image=code_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def decide(
    model: str,
    tag: str,
    split: str = "dev",
    max_cases: int = 0,
    latency_cases: int = 12,
    skip_generative: bool = False,
) -> dict:
    """Scores ``model`` on dev in decision mode and, unless skipped, on the generative path at temperature 0 in the
    same process. The final split is refused: decision mode was designed after it was scored.
    """
    if split != "dev" and not split.startswith("fresh"):
        raise ValueError("decision mode is scored on dev or on a fresh draw, never on the final split or dev2")
    _prep_and_build_private_data()
    out_path = f"/mnt/halo/reports/triage/v2/decision_{tag}_{split}.json"
    cmd = [
        "python3",
        "projects/triage_rl_qwen35/decide_triage.py",
        f"--model={model}",
        f"--eval-data=/mnt/halo/data/triage_rl_qwen35/env_{split}.jsonl",
        f"--chat-template={CHAT_TEMPLATE}",
        f"--batch-size={EVAL_BATCH_SIZE}",
        f"--latency-cases={latency_cases}",
        f"--out={out_path}",
    ]
    if max_cases:
        cmd.append(f"--max-cases={max_cases}")
    if skip_generative:
        cmd.append("--skip-generative")
    subprocess.run(cmd, cwd="/workspace", check=True)
    volume.commit()
    report = json.loads(Path(out_path).read_text(encoding="utf-8"))
    return {name: {k: v for k, v in path.items() if k != "per_case"} for name, path in report["paths"].items()}


@app.function(
    image=code_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def external(
    model: str,
    tag: str,
    task: str = "threat_intel_reasoning",
    questions_revision: str = "",
    reports_revision: str = "",
    batch_size: int = 8,
    max_items: int = 0,
) -> dict:
    """Scores ``model`` on one CyberSOCEval task. Evaluation only; the report holds no benchmark text."""
    out_path = f"/mnt/halo/reports/triage/v2/external_{tag}_{task}.json"
    cmd = [
        "python3",
        "projects/triage_rl_qwen35/eval_external.py",
        f"--model={model}",
        f"--task={task}",
        f"--chat-template={CHAT_TEMPLATE}",
        f"--batch-size={batch_size}",
        f"--out={out_path}",
    ]
    if questions_revision:
        cmd.append(f"--questions-revision={questions_revision}")
    if reports_revision:
        cmd.append(f"--reports-revision={reports_revision}")
    if max_items:
        cmd.append(f"--max-items={max_items}")
    if task == "attack_holdout":
        # Built in the container's own disk: a training run may be reading the copies on the volume.
        data_dir = "/tmp/defense_build"  # noqa: S108
        for builder, source in (("build_triage_data.py", []), ("build_defense_data.py", [f"--triage-dir={data_dir}"])):
            script = f"projects/triage_rl_qwen35/{builder}"
            subprocess.run(["python3", script, *source, f"--out-dir={data_dir}"], cwd="/workspace", check=True)
        cmd.append(f"--items-file={data_dir}/defense_holdout.jsonl")
    subprocess.run(cmd, cwd="/workspace", check=True)
    volume.commit()
    report = json.loads(Path(out_path).read_text(encoding="utf-8"))
    return {k: v for k, v in report.items() if k != "per_item"}


@app.function(
    image=code_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def eval_fresh(model: str, tag: str, draw_seed: int, seeds: str = "42,43,44", temperature: float = 0.2) -> dict:
    """Scores ``model`` on a fresh triage draw with the frozen evaluator and its main settings."""
    if draw_seed in (2026, 2027, 2028, 2029, 2030):
        raise ValueError("that seed has been drawn before")
    data_path = f"/workspace/data/env_fresh{draw_seed}.jsonl"
    Path(data_path).parent.mkdir(parents=True, exist_ok=True)
    builder = "projects/triage_rl_qwen35/build_triage_data.py"
    subprocess.run(
        ["python3", builder, f"--fresh-eval-seed={draw_seed}", f"--fresh-eval-out={data_path}"],
        cwd="/workspace",
        check=True,
    )
    suffix = "" if temperature else "-t0"
    out_path = f"/mnt/halo/reports/triage/v2/eval_{tag}{suffix}_fresh{draw_seed}.json"
    subprocess.run(
        [
            "python3",
            "projects/triage_rl_qwen35/eval_triage.py",
            f"--model={model}",
            f"--eval-data={data_path}",
            f"--chat-template={CHAT_TEMPLATE}",
            f"--seeds={seeds}",
            f"--batch-size={EVAL_BATCH_SIZE}",
            f"--temperature={temperature}",
            "--max-new-tokens=1536",
            f"--out={out_path}",
        ],
        cwd="/workspace",
        check=True,
    )
    volume.commit()
    report = json.loads(Path(out_path).read_text(encoding="utf-8"))
    return {k: v for k, v in report.items() if k not in ("per_case", "sample_failures_seed0")}


@app.function(
    image=code_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_multitask(seed: int = 42, tag: str = "multitask-s42") -> dict:
    """The one multi-task run: builds both data sets, trains from the released model, merges and times each part."""
    started = time.monotonic()
    _prep_and_build_private_data()
    data_dir = "/mnt/halo/data/triage_rl_qwen35"
    subprocess.run(
        [
            "python3",
            "projects/triage_rl_qwen35/build_defense_data.py",
            f"--triage-dir={data_dir}",
            f"--out-dir={data_dir}",
        ],
        cwd="/workspace",
        check=True,
    )
    built = time.monotonic()
    adapter_out = f"/mnt/halo/checkpoints/{tag}-lora"
    merged_out = f"/mnt/halo/checkpoints/{tag}-merged"
    subprocess.run(
        [
            "python3",
            "scripts/training/sft.py",
            "projects/triage_rl_qwen35/multitask/sft-multitask-qwen3.5-9b-lora.yaml",
            f"--output_dir={adapter_out}",
            f"--seed={seed}",
            "--report_to=none",
        ],
        cwd="/workspace",
        check=True,
    )
    trained = time.monotonic()
    _merge_adapter(_saved_adapter_dir(adapter_out), merged_out)
    volume.commit()
    build_report = json.loads(Path(data_dir, "defense_build_report.json").read_text(encoding="utf-8"))
    return {
        "merged_dir": merged_out,
        "data_seconds": round(built - started, 1),
        "train_seconds": round(trained - built, 1),
        "merge_seconds": round(time.monotonic() - trained, 1),
        "data": build_report,
    }
