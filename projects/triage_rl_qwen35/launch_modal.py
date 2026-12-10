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

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import modal

GPU_TYPE = os.environ.get("HALO_MODAL_GPU", "B200")
HALO_IMAGE_TAG = "blackwell-1.3.0" if GPU_TYPE.startswith("B") else "hopper-1.3.0"
_LOCAL_PROJECT_DIR = Path(__file__).resolve().parent
CHAT_TEMPLATE = "jinja-templates/qwen3/qwen3.5-native.jinja"
# One batch size for every checkpoint of a comparison: the evaluator seeds each batch by its offset, so a different
# batch size draws different samples.
EVAL_BATCH_SIZE = 16
STAGE_TWO_PINS = "projects/triage_rl_qwen35/configs/stage-two-pins.json"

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

transfer_image = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub>=2.5.0")

volume = modal.Volume.from_name("halo-defsec-runs", create_if_missing=True, version=2)


def _file_digests(root: Path) -> dict[str, str]:
    """SHA-256 of every file under ``root``, keyed by its path relative to ``root``."""
    digests = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 24), b""):
                digest.update(chunk)
        digests[path.relative_to(root).as_posix()] = digest.hexdigest()
    return digests


def _verify_stage_two_parent(base: str) -> dict[str, str]:
    """Raises unless ``base`` and the image's chat template are the files ``STAGE_TWO_PINS`` names; returns the
    digests both arms record.
    """
    pins = json.loads(Path("/workspace", STAGE_TWO_PINS).read_text(encoding="utf-8"))
    template = hashlib.sha256(Path("/workspace", CHAT_TEMPLATE).read_bytes()).hexdigest()
    if template != pins["chat_template_sha256"]:
        raise RuntimeError(f"{CHAT_TEMPLATE} hashes to {template}, not the pinned {pins['chat_template_sha256']}")
    found = _file_digests(Path(base))
    if found != pins["parent_checkpoint"]["files"]:
        differing = sorted(
            name
            for name in found.keys() | pins["parent_checkpoint"]["files"].keys()
            if found.get(name) != pins["parent_checkpoint"]["files"].get(name)
        )
        raise RuntimeError(f"{base} is not the pinned Stage 2 parent; differing files: {differing}")
    manifest = hashlib.sha256(json.dumps(found, sort_keys=True).encode()).hexdigest()
    return {"parent_manifest_sha256": manifest, "chat_template_sha256": template}


def _prep_and_build_private_data() -> None:
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "data/triage_rl_qwen35", "reports/triage"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    ws_data = Path("/workspace/data")
    ws_data.mkdir(parents=True, exist_ok=True)
    link = ws_data / "triage_rl_qwen35"
    if not link.exists():
        link.symlink_to("/mnt/halo/data/triage_rl_qwen35")

    for target in (["--out-dir", "/mnt/halo/data/triage_rl_qwen35"], ["--dev2-out", f"{ws_data}/env_dev2.jsonl"]):
        subprocess.run(
            ["python3", "projects/triage_rl_qwen35/build_triage_data.py", *target], cwd="/workspace", check=True
        )


@app.function(
    image=base_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=30 * 60,
)
def smoke_check(model_id: str = "Qwen/Qwen3.5-9B") -> dict:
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
    cpu=2,
    timeout=10 * 60,
)
def run_halo_env_tests() -> dict:
    """Run test_halo_env.py inside the Halo image on CPU."""
    proc = subprocess.run(
        ["python3", "projects/triage_rl_qwen35/test_halo_env.py", "-v"],
        cwd="/workspace",
        capture_output=True,
        text=True,
        check=False,
    )
    print(proc.stdout, flush=True)
    print(proc.stderr, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"test_halo_env.py failed with exit code {proc.returncode}")
    return {"status": "ok", "returncode": proc.returncode}


@app.function(
    image=code_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def eval_dev_suite(
    model: str = "Qwen/Qwen3.5-9B",
    tag: str = "base",
    batch_size: int = EVAL_BATCH_SIZE,
    seeds: str = "42,43,44",
    enable_thinking: bool = False,
    max_new_tokens: int = 0,
    max_cases: int = 0,
) -> dict:
    """The tool-using eval and both controls on dev, in one job. ``max_new_tokens`` 0 keeps the evaluator's default;
    a thinking run needs room for the reasoning before the reply.
    """
    _prep_and_build_private_data()
    return _evaluate_controls(model, tag, batch_size, seeds, enable_thinking, max_new_tokens, max_cases)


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
    split: str = "dev",
    control: str = "none",
    batch_size: int = EVAL_BATCH_SIZE,
    seeds: str = "42,43,44",
    enable_thinking: bool = False,
    max_new_tokens: int = 0,
    merge_adapter: bool = False,
    temperature: float = 0.2,
    max_cases: int = 0,
    first_case_per_group: bool = False,
) -> dict:
    """Scores ``model`` on ``split`` (dev while choices are open, final once they are frozen). The report name carries
    the dataset version, so the first run's ``eval_base.json`` on the volume is never overwritten.
    """
    _prep_and_build_private_data()
    if merge_adapter:
        merged_dir = f"/mnt/halo/checkpoints/{tag}-merged"
        _merge_adapter(model, merged_dir)
        volume.commit()
        model = merged_dir
    return _evaluate(
        model,
        f"{tag}_{split}" + ("" if control == "none" else f"_{control}"),
        split,
        control,
        batch_size,
        seeds,
        enable_thinking,
        max_new_tokens,
        max_cases,
        temperature=temperature,
        first_case_per_group=first_case_per_group,
    )


@app.function(
    image=code_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def eval_from_download(model: str = "Qwen/Qwen3.5-9B", tag: str = "base-download", max_new_tokens: int = 1536) -> dict:
    """Times one dev seed of ``model`` from an empty cache: the download, then loading and scoring."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415  # in the image only

    _prep_and_build_private_data()
    os.environ["HF_HOME"] = "/tmp/hf-empty"
    started = time.monotonic()
    local = snapshot_download(model, cache_dir="/tmp/hf-empty/hub", ignore_patterns=["adapter/*", "*.md"])
    download_seconds = round(time.monotonic() - started, 1)
    report = _evaluate(local, f"{tag}_dev", "dev", seeds="42", max_new_tokens=max_new_tokens)
    timing = {
        "download_seconds": download_seconds,
        "load_and_evaluation_seconds": report["wall_seconds_including_model_load"],
    }
    print(json.dumps(timing), flush=True)  # noqa: T201
    return timing


@app.function(
    image=code_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def eval_general(model: str = "Qwen/Qwen3.5-9B", tag: str = "base", enable_thinking: bool = False) -> dict:
    """Scores ``model`` on the GSM8K slice and the plain-chat prompts of ``eval_general.py``."""
    name = f"general_{tag}" + ("_thinking" if enable_thinking else "")
    out_path = f"/mnt/halo/reports/triage/v2/{name}.json"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = ["python3", "projects/triage_rl_qwen35/eval_general.py", "--model", model, "--out", out_path]
    cmd += ["--chat-template", CHAT_TEMPLATE] + (
        ["--enable-thinking", "--max-new-tokens=4096"] if enable_thinking else []
    )
    subprocess.run(cmd, cwd="/workspace", check=True)
    volume.commit()
    return json.loads(Path(out_path).read_text(encoding="utf-8"))


@app.function(
    image=code_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def score_stage_two_save(
    model: str,
    tag: str,
    merge_adapter: bool = False,
    base: str = "/mnt/halo/checkpoints/sft-recovery-s42-r2-merged",
) -> dict:
    """Scores one Stage 2 save as the Stage 2 rules ask: dev at temperature 0.2 over three seeds, dev once at
    temperature 0, and the full-evidence control. Returns each report without its per-case rows. An adapter is
    merged first, onto the pinned parent ``base`` under the path the training job knew it by.
    """
    _prep_and_build_private_data()
    if merge_adapter:
        _verify_stage_two_parent(base)
        trained_on = Path(json.loads(Path(model, "adapter_config.json").read_text())["base_model_name_or_path"])
        if not trained_on.exists():
            trained_on.parent.mkdir(parents=True, exist_ok=True)
            trained_on.symlink_to(base)
        merged_dir = f"/mnt/halo/checkpoints/{tag}-merged"
        _merge_adapter(model, merged_dir)
        volume.commit()
        model = merged_dir
    reports = {
        "dev": _evaluate(model, f"{tag}_dev", "dev"),
        "dev_t0": _evaluate(model, f"{tag}-t0_dev", "dev", seeds="42", temperature=0.0),
        "dev_full_evidence": _evaluate(model, f"{tag}_dev_full-evidence", "dev", "full-evidence"),
    }
    return {name: {k: v for k, v in r.items() if not isinstance(v, list)} for name, r in reports.items()}


def _evaluate(
    model: str,
    name: str,
    split: str,
    control: str = "none",
    batch_size: int = EVAL_BATCH_SIZE,
    seeds: str = "42,43,44",
    enable_thinking: bool = False,
    max_new_tokens: int = 0,
    max_cases: int = 0,
    temperature: float = 0.2,
    first_case_per_group: bool = False,
) -> dict:
    out_path = f"/mnt/halo/reports/triage/v2/eval_{name}.json"
    cmd = [
        "python3",
        "projects/triage_rl_qwen35/eval_triage.py",
        "--model",
        model,
        "--eval-data",
        "/workspace/data/env_dev2.jsonl" if split == "dev2" else f"/mnt/halo/data/triage_rl_qwen35/env_{split}.jsonl",
        "--chat-template",
        CHAT_TEMPLATE,
        "--control",
        control,
        "--seeds",
        seeds,
        "--batch-size",
        str(batch_size),
        "--temperature",
        str(temperature),
        "--out",
        out_path,
    ]
    if enable_thinking:
        cmd.append("--enable-thinking")
    if max_new_tokens:
        cmd.append(f"--max-new-tokens={max_new_tokens}")
    if max_cases:
        cmd.append(f"--max-cases={max_cases}")
    if first_case_per_group:
        cmd.append("--first-case-per-group")
    started = time.monotonic()
    subprocess.run(cmd, cwd="/workspace", check=True)
    report = json.loads(Path(out_path).read_text(encoding="utf-8"))
    report["wall_seconds_including_model_load"] = round(time.monotonic() - started, 1)
    Path(out_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    return report


def _evaluate_controls(
    model: str,
    tag: str,
    batch_size: int = EVAL_BATCH_SIZE,
    seeds: str = "42,43,44",
    enable_thinking: bool = False,
    max_new_tokens: int = 0,
    max_cases: int = 0,
) -> dict:
    """Scores ``model`` on dev with tools and under both controls, and returns each report without its per-case rows."""
    results = {}
    for control in ("none", "alert-only", "full-evidence"):
        name = f"{tag}_dev" + ("" if control == "none" else f"_{control}")
        report = _evaluate(model, name, "dev", control, batch_size, seeds, enable_thinking, max_new_tokens, max_cases)
        results[control] = {k: v for k, v in report.items() if k not in ("per_case", "sample_failures_seed0")}
    print(json.dumps(results, indent=2), flush=True)
    return results


def _saved_adapter_dir(output_dir: str) -> str:
    """The directory that holds the trained adapter: ``output_dir`` when the run saved one there, else its newest
    ``checkpoint-*``. Raises when neither holds an ``adapter_config.json``.
    """
    root = Path(output_dir)
    steps = sorted(root.glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[1]), reverse=True)
    for candidate in (root, *steps):
        if (candidate / "adapter_config.json").exists():
            return str(candidate)
    raise FileNotFoundError(f"No adapter_config.json under {output_dir} or its checkpoint-* directories")


def _merge_adapter(adapter_dir: str, merged_dir: str) -> None:
    subprocess.run(
        [
            "python3",
            "scripts/after_training/merge_peft_adapters.py",
            f"--adapter_dir={adapter_dir}",
            f"--output_dir={merged_dir}",
        ],
        cwd="/workspace",
        check=True,
    )


def _record_lineage(name: str, **entry: object) -> None:
    path = Path("/mnt/halo/reports/triage/v2/checkpoint_lineage.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    lineage = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    lineage[name] = entry
    path.write_text(json.dumps(lineage, indent=2) + "\n", encoding="utf-8")


@app.function(
    image=code_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_sft(
    seed: int = 42,
    hub_model_id: str = "",
    batch_size: int = EVAL_BATCH_SIZE,
    seeds: str = "42,43,44",
    enable_thinking: bool = False,
    max_new_tokens: int = 0,
) -> dict:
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
    adapter_dir = _saved_adapter_dir(sft_out)
    _merge_adapter(adapter_dir, merged_out)
    _record_lineage(f"sft_s{seed}", base="Qwen/Qwen3.5-9B", adapter_dir=adapter_dir, merged_dir=merged_out)
    volume.commit()
    return _evaluate_controls(merged_out, f"sft_s{seed}", batch_size, seeds, enable_thinking, max_new_tokens)


@app.function(
    image=code_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_sft_recovery(
    seed: int = 42, batch_size: int = EVAL_BATCH_SIZE, seeds: str = "42,43,44", max_new_tokens: int = 0
) -> dict:
    """Stage 1b: continues the merged Stage 1 checkpoint of ``seed`` on the reference and recovery investigations,
    merges the result and scores it on dev with tools and under both controls.
    """
    _prep_and_build_private_data()
    base = f"/mnt/halo/checkpoints/sft-qwen3.5-9b-triage-merged-s{seed}"
    adapter_out = f"/mnt/halo/checkpoints/sft-recovery-qwen3.5-9b-triage-lora-s{seed}"
    merged_out = f"/mnt/halo/checkpoints/sft-recovery-qwen3.5-9b-triage-merged-s{seed}"
    subprocess.run(
        [
            "python3",
            "scripts/training/sft.py",
            "projects/triage_rl_qwen35/configs/sft-recovery-qwen3.5-9b-triage-lora.yaml",
            f"--model_name_or_path={base}",
            f"--output_dir={adapter_out}",
            f"--seed={seed}",
            "--report_to=none",
        ],
        cwd="/workspace",
        check=True,
    )
    adapter_dir = _saved_adapter_dir(adapter_out)
    _merge_adapter(adapter_dir, merged_out)
    _record_lineage(f"sft_recovery_s{seed}", base=base, adapter_dir=adapter_dir, merged_dir=merged_out)
    volume.commit()
    return _evaluate_controls(merged_out, f"sft-recovery_s{seed}", batch_size, seeds, False, max_new_tokens)


@app.function(
    image=transfer_image,
    cpu=4,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def stage_parent_checkpoint(bucket_dir: str, base: str = "/mnt/halo/checkpoints/sft-recovery-s42-r2-merged") -> dict:
    """Copies ``base`` to ``<bucket_dir>/model`` in the private HF bucket, reads the copy back and raises unless
    every file's SHA-256 matches. Returns the per-file digests, which ``STAGE_TWO_PINS`` records.
    """
    source = _file_digests(Path(base))
    remote = f"hf://buckets/{bucket_dir}/model"
    readback = Path("/tmp/readback")
    subprocess.run(["hf", "buckets", "sync", base, remote], check=True)
    subprocess.run(["hf", "buckets", "sync", remote, str(readback)], check=True)
    if _file_digests(readback) != source:
        raise RuntimeError(f"{remote} read back with different bytes than {base}")
    print(json.dumps(source, indent=2), flush=True)  # noqa: T201
    return source


@app.function(
    image=transfer_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3600,
)
def fetch_run(bucket_dir: str, tag: str) -> dict:
    """Copies an HF Jobs run directory from the private bucket to ``/mnt/halo/checkpoints/<tag>-lora`` and records
    the run in the lineage with each saved adapter's SHA-256.
    """
    out = Path(f"/mnt/halo/checkpoints/{tag}-lora")
    subprocess.run(["hf", "buckets", "sync", f"hf://buckets/{bucket_dir}", str(out)], check=True)
    adapters = {
        path.parent.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(out.glob("checkpoint-*/adapter_model.safetensors"))
    }
    entry = {"bucket_dir": bucket_dir, "adapter_dir": str(out), "adapter_sha256": adapters}
    _record_lineage(tag, **entry)
    volume.commit()
    print(json.dumps(entry, indent=2), flush=True)  # noqa: T201
    return entry


@app.function(
    image=code_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def train_sft_continuation(
    base: str = "/mnt/halo/checkpoints/sft-recovery-s42-r2-merged",
    tag: str = "sft-continuation-s42",
    seed: int = 42,
    revision: str = "",
) -> dict:
    """Stage 2a: continues ``base`` on one supervised investigation per alert the GRPO arm draws, and merges every
    saved step for scoring. Returns the lineage entry, which names the pool and the alerts trained on.
    """
    from transformers import AutoTokenizer  # noqa: PLC0415  # in the image only

    parent = _verify_stage_two_parent(base)
    _prep_and_build_private_data()
    data_dir = Path("/mnt/halo/data/triage_rl_qwen35")
    stage_two = json.loads((data_dir / "build_report.json").read_text(encoding="utf-8"))["stage_two"]
    rows = [json.loads(line) for line in (data_dir / "sft_continuation_train.jsonl").open(encoding="utf-8")]
    tokenizer = AutoTokenizer.from_pretrained(base)
    template = Path("/workspace", CHAT_TEMPLATE).read_text(encoding="utf-8")
    trajectory_tokens = 0
    for row in rows:
        for message in row["messages"]:
            for call in message.get("tool_calls", ()):
                call["function"]["arguments"] = json.loads(call["function"]["arguments"])
        trajectory_tokens += len(
            tokenizer.apply_chat_template(
                row["messages"], tools=json.loads(row["tools"]), chat_template=template, enable_thinking=False
            )
        )
    adapter_out = f"/mnt/halo/checkpoints/{tag}-lora"
    subprocess.run(
        [
            "python3",
            "scripts/training/sft.py",
            "projects/triage_rl_qwen35/configs/sft-continuation-qwen3.5-9b-triage-lora.yaml",
            f"--model_name_or_path={base}",
            f"--output_dir={adapter_out}",
            f"--seed={seed}",
            "--report_to=none",
        ],
        cwd="/workspace",
        check=True,
    )
    merged = {}
    for checkpoint in sorted(Path(adapter_out).glob("checkpoint-*"), key=lambda p: int(p.name.rsplit("-", 1)[1])):
        merged[checkpoint.name] = f"/mnt/halo/checkpoints/{tag}-{checkpoint.name.rsplit('-', 1)[1]}-merged"
        _merge_adapter(str(checkpoint), merged[checkpoint.name])
    entry = {
        "base": base,
        **parent,
        "project_revision": revision,
        "seed": seed,
        "adapter_dir": adapter_out,
        "merged_dirs": merged,
        "pool_rows_digest": stage_two["pool_rows_digest"],
        "draw_case_ids": stage_two["draw_case_ids"],
        "trajectory_ids": stage_two["continuation_row_ids"],
        "trajectories": len(rows),
        "trajectory_tokens": trajectory_tokens,
    }
    _record_lineage(tag, **entry)
    volume.commit()
    print(json.dumps(entry, indent=2), flush=True)  # noqa: T201
    return entry


@app.function(
    image=code_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_i2c_grpo(sft_seed: int = 42, grpo_seed: int = 42, hub_model_id: str = "") -> dict:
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

    adapter_dir = _saved_adapter_dir(grpo_out)
    _record_lineage(f"i2c_grpo_s{grpo_seed}", base=sft_merged, adapter_dir=adapter_dir)
    return _evaluate(adapter_dir, f"i2c_grpo_s{grpo_seed}_dev", "dev")
