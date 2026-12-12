"""Modal launcher for the decision-mode experiment. It adds one function to the app of ``launch_modal.py`` and
changes nothing there:
  MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run --detach projects/triage_rl_qwen35/launch_modal_decision.py::decide \
      --model /mnt/halo/checkpoints/env-grpo-s42-stage2-60-merged --tag candidate
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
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
    items_file: str = "",
) -> dict:
    """Scores ``model`` on one CyberSOCEval task. Evaluation only; the report holds no benchmark text."""
    # Held-out questions already on the volume are scored under their file's name, as the attack_holdout task.
    out_path = f"/mnt/halo/reports/triage/v2/external_{tag}_{Path(items_file).stem if items_file else task}.json"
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
    if items_file:
        cmd.append(f"--items-file={items_file}")
    elif task == "attack_holdout":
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


GRPO_MERGED = "/mnt/halo/checkpoints/env-grpo-s42-stage2-60-merged"
DATA_DIR = "/mnt/halo/data/triage_rl_qwen35"


@app.function(
    image=code_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=2 * 3600,
)
def build_replay(model: str = GRPO_MERGED, tag: str = "grpo60") -> dict:
    """Writes the replay rows: ``model``'s own graded investigations of the GRPO training pool."""
    _prep_and_build_private_data()
    out_dir = f"{DATA_DIR}/replay_{tag}"
    subprocess.run(
        [
            "python3",
            "projects/triage_rl_qwen35/build_replay_data.py",
            f"--model={model}",
            f"--cases={DATA_DIR}/env_rl_train.jsonl",
            f"--chat-template={CHAT_TEMPLATE}",
            f"--batch-size={EVAL_BATCH_SIZE}",
            f"--out-dir={out_dir}",
        ],
        cwd="/workspace",
        check=True,
    )
    volume.commit()
    return json.loads(Path(out_dir, "replay_build_report.json").read_text(encoding="utf-8"))


def _fetch_detection_sources(root: Path) -> dict[str, Path]:
    """Sigma, Splunk security content, D3FEND and ATT&CK at the versions the builders pin."""
    sys.path.insert(0, "/workspace/projects/triage_rl_qwen35")
    import build_defense_data  # noqa: PLC0415
    import build_detection_data  # noqa: PLC0415

    root.mkdir(parents=True, exist_ok=True)
    paths = {}
    repos = {
        "sigma": ("SigmaHQ/sigma", build_detection_data.SIGMA_COMMIT),
        "splunk": ("splunk/security_content", build_detection_data.SPLUNK_COMMIT),
    }
    for name, (repo, commit) in repos.items():
        archive = root / f"{name}.tar.gz"
        urllib.request.urlretrieve(f"https://codeload.github.com/{repo}/tar.gz/{commit}", archive)  # noqa: S310
        with tarfile.open(archive) as handle:
            handle.extractall(root / name, filter="data")
        paths[name] = next((root / name).iterdir())
    paths["d3fend"] = root / "d3fend.json"
    version = build_detection_data.D3FEND_VERSION
    urllib.request.urlretrieve(  # noqa: S310
        f"https://d3fend.mitre.org/ontologies/d3fend/{version}/d3fend.json", paths["d3fend"]
    )
    paths["attack"] = root / "enterprise-attack.json"
    urllib.request.urlretrieve(build_defense_data.ATTACK_URL, paths["attack"])  # noqa: S310
    return paths


@app.function(
    image=code_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_consolidation(
    seed: int = 42,
    tag: str = "consolidation-s42",
    parent: str = GRPO_MERGED,
    replay_tag: str = "grpo60",
    triage_copies: int = 3,
    build_only: bool = False,
) -> dict:
    """The one consolidation run: builds the set from the frozen replay rows, trains from ``parent``, merges."""
    started = time.monotonic()
    _prep_and_build_private_data()
    sources = _fetch_detection_sources(Path("/tmp/detection_sources"))  # noqa: S108
    subprocess.run(
        [
            "python3",
            "projects/triage_rl_qwen35/build_detection_data.py",
            f"--triage-rows={DATA_DIR}/replay_{replay_tag}/replay_train.jsonl",
            f"--triage-copies={triage_copies}",
            f"--triage-dir={DATA_DIR}",
            f"--attack={sources['attack']}",
            f"--sigma={sources['sigma']}",
            f"--splunk={sources['splunk']}",
            f"--d3fend={sources['d3fend']}",
            f"--out-dir={DATA_DIR}",
        ],
        cwd="/workspace",
        check=True,
    )
    volume.commit()
    build_report = json.loads(Path(DATA_DIR, "detection_build_report.json").read_text(encoding="utf-8"))
    if build_only:
        return build_report
    built = time.monotonic()
    adapter_out = f"/mnt/halo/checkpoints/{tag}-lora"
    merged_out = f"/mnt/halo/checkpoints/{tag}-merged"
    subprocess.run(
        [
            "python3",
            "scripts/training/sft.py",
            "projects/triage_rl_qwen35/consolidation/sft-consolidation-qwen3.5-9b-lora.yaml",
            f"--model_name_or_path={parent}",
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
    return {
        "merged_dir": merged_out,
        "data_seconds": round(built - started, 1),
        "train_seconds": round(trained - built, 1),
        "merge_seconds": round(time.monotonic() - trained, 1),
        "data": build_report,
    }


ANALYST_SOURCES = "/mnt/halo/sources/analyst"


def _fetch_analyst_sources(root: Path) -> dict[str, Path]:
    """The CWE catalogue, ATT&CK and the CTIBench files read for exclusion; the NVD feed is the volume's pinned copy."""
    from huggingface_hub import hf_hub_download  # noqa: PLC0415

    sys.path.insert(0, "/workspace/projects/triage_rl_qwen35")
    import build_analyst_data  # noqa: PLC0415
    import build_defense_data  # noqa: PLC0415
    import eval_external  # noqa: PLC0415

    root.mkdir(parents=True, exist_ok=True)
    archive = root / "cwec.xml.zip"
    urllib.request.urlretrieve(build_analyst_data.CWE_CATALOGUE, archive)  # noqa: S310
    with zipfile.ZipFile(archive) as handle:
        name = handle.namelist()[0]
        handle.extract(name, root)
    attack = root / "enterprise-attack.json"
    urllib.request.urlretrieve(build_defense_data.ATTACK_URL, attack)  # noqa: S310
    benchmark = root / "benchmark"
    benchmark.mkdir(exist_ok=True)
    for file in (*build_analyst_data.BENCHMARK_CVE_FILES, build_analyst_data.BENCHMARK_SOFTWARE_FILE):
        path = hf_hub_download(
            eval_external.CTI_BENCH, file, repo_type="dataset", revision=eval_external.CTI_BENCH_REVISION
        )
        shutil.copyfile(path, benchmark / file)
    return {
        "nvd": Path(ANALYST_SOURCES, "nvdcve-2.0-2025.json.gz"),
        "cwe": root / name,
        "attack": attack,
        "benchmark": benchmark,
    }


@app.function(
    image=code_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_analyst(
    seed: int = 42,
    tag: str = "analyst-s42",
    parent: str = GRPO_MERGED,
    replay_tag: str = "grpo60",
    triage_copies: int = 3,
    build_only: bool = False,
) -> dict:
    """The one analyst run: builds the set from the frozen replay and detection rows, trains from ``parent``, merges."""
    started = time.monotonic()
    _prep_and_build_private_data()
    sources = _fetch_analyst_sources(Path("/tmp/analyst_sources"))  # noqa: S108
    subprocess.run(
        [
            "python3",
            "projects/triage_rl_qwen35/build_analyst_data.py",
            f"--triage-rows={DATA_DIR}/replay_{replay_tag}/replay_train.jsonl",
            f"--triage-copies={triage_copies}",
            f"--triage-dir={DATA_DIR}",
            f"--detection-rows={DATA_DIR}/detection_train.jsonl",
            f"--nvd={sources['nvd']}",
            f"--cwe={sources['cwe']}",
            f"--attack={sources['attack']}",
            f"--benchmark-dir={sources['benchmark']}",
            f"--out-dir={DATA_DIR}",
        ],
        cwd="/workspace",
        check=True,
    )
    volume.commit()
    build_report = json.loads(Path(DATA_DIR, "analyst_build_report.json").read_text(encoding="utf-8"))
    if build_only:
        return build_report
    built = time.monotonic()
    adapter_out = f"/mnt/halo/checkpoints/{tag}-lora"
    merged_out = f"/mnt/halo/checkpoints/{tag}-merged"
    subprocess.run(
        [
            "python3",
            "scripts/training/sft.py",
            "projects/triage_rl_qwen35/analyst/sft-analyst-qwen3.5-9b-lora.yaml",
            f"--model_name_or_path={parent}",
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
    return {
        "merged_dir": merged_out,
        "data_seconds": round(built - started, 1),
        "train_seconds": round(trained - built, 1),
        "merge_seconds": round(time.monotonic() - trained, 1),
        "data": build_report,
    }


@app.function(
    image=code_image,
    gpu=GPU_TYPE,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def rerun_analyst_stage(seed: int = 42, tag: str = "analyst-rerun-s42") -> dict:
    """Times run_analyst_stage.sh from a clean start, on the volume's copies of the checkpoint and the rows."""
    root = f"/tmp/{tag}"  # noqa: S108
    env = {
        **os.environ,
        "TRIAGE_ANALYST_ROOT": root,
        "TRIAGE_ANALYST_PARENT": GRPO_MERGED,
        "TRIAGE_ANALYST_ROWS": f"{DATA_DIR}/multitask3_train.jsonl",
    }
    started = time.monotonic()
    subprocess.run(
        ["bash", "projects/triage_rl_qwen35/run_analyst_stage.sh", str(seed)], cwd="/workspace", env=env, check=True
    )
    seconds = round(time.monotonic() - started, 1)
    merged_out = f"/mnt/halo/checkpoints/{tag}-merged"
    shutil.copytree(f"{root}/analyst-merged", merged_out, dirs_exist_ok=True)
    volume.commit()
    return {"merged_dir": merged_out, "script_seconds": seconds}


@app.function(
    image=code_image,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=3 * 3600,
)
def upload_checkpoint(repo: str, tag: str = "analyst-s42") -> dict:
    """Uploads a merged checkpoint and its adapter to a private HuggingFace model repository, and lists its files."""
    from huggingface_hub import HfApi  # noqa: PLC0415

    api = HfApi()
    api.create_repo(repo, private=True, exist_ok=True)
    if not api.repo_info(repo).private:
        raise SystemExit(f"{repo} is public; this function uploads to private repositories only")
    api.upload_folder(repo_id=repo, folder_path=f"/mnt/halo/checkpoints/{tag}-merged", ignore_patterns=["README.md"])
    adapter = _saved_adapter_dir(f"/mnt/halo/checkpoints/{tag}-lora")
    api.upload_folder(
        repo_id=repo, folder_path=adapter, path_in_repo="adapter", allow_patterns=["adapter_*", "*.json", "*.jinja"]
    )
    info = api.repo_info(repo, files_metadata=True)
    return {
        "revision": info.sha,
        "files": {s.rfilename: s.lfs.sha256 if s.lfs else s.blob_id for s in info.siblings},
    }


@app.function(image=code_image, gpu=GPU_TYPE, volumes={"/mnt/halo": volume}, timeout=3 * 3600)
def verify_public_run(seed: int = 42, tag: str = "analyst-public") -> dict:
    """Runs the manifest's run command and its evaluation inputs with no HuggingFace token and an empty cache.

    The published analyst checkpoint is then scored on draw A at one seed, to compare with the saved rows.
    """
    from huggingface_hub import hf_hub_download, snapshot_download  # noqa: PLC0415  # in the image only

    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        if os.environ.get(name):
            raise RuntimeError(f"{name} is set: this check has to run without a token")
    os.environ["HF_HOME"] = f"/tmp/{tag}-hf"  # noqa: S108
    root = f"/tmp/{tag}"  # noqa: S108
    started = time.monotonic()
    subprocess.run(
        ["bash", "projects/triage_rl_qwen35/run_analyst_stage.sh", str(seed)],
        cwd="/workspace",
        env={**os.environ, "TRIAGE_ANALYST_ROOT": root},
        check=True,
    )
    result = {"run_command_seconds": round(time.monotonic() - started, 1)}
    result["merged_files"] = sorted(path.name for path in Path(f"{root}/analyst-merged").iterdir())

    started = time.monotonic()
    published = snapshot_download(
        "LeoTem/qwen3.5-9b-soc-analyst",
        revision="3aa30f8312459e1c3669cca953b00ef6a9934268",
        ignore_patterns=["adapter/*", "*.md"],
    )
    result["checkpoint_download_seconds"] = round(time.monotonic() - started, 1)
    draw_b = hf_hub_download("LeoTem/halo-alert-triage-eval", "env_fresh2032.jsonl", repo_type="dataset")
    builder = "projects/triage_rl_qwen35/build_triage_data.py"
    for draw_seed in (2031, 2032):
        subprocess.run(
            [
                "python3",
                builder,
                f"--fresh-eval-seed={draw_seed}",
                f"--fresh-eval-out={root}/env_fresh{draw_seed}.jsonl",
            ],
            cwd="/workspace",
            check=True,
        )
    result["draw_b_built_matches_published"] = (
        Path(draw_b).read_bytes() == Path(f"{root}/env_fresh2032.jsonl").read_bytes()
    )
    out_path = f"/mnt/halo/reports/triage/v2/eval_fresh-{tag}_seed42_fresh2031.json"
    started = time.monotonic()
    subprocess.run(
        [
            "python3",
            "projects/triage_rl_qwen35/eval_triage.py",
            f"--model={published}",
            f"--eval-data={root}/env_fresh2031.jsonl",
            f"--chat-template={CHAT_TEMPLATE}",
            "--seeds=42",
            f"--batch-size={EVAL_BATCH_SIZE}",
            "--max-new-tokens=1536",
            f"--out={out_path}",
        ],
        cwd="/workspace",
        check=True,
    )
    result["load_and_evaluation_seconds"] = round(time.monotonic() - started, 1)
    Path(f"/mnt/halo/reports/triage/v2/{tag}_timing.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    volume.commit()
    print(json.dumps(result), flush=True)  # noqa: T201
    return result
