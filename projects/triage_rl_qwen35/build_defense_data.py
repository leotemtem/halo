"""Builds the multi-task training set: the triage investigations plus defensive questions generated from ATT&CK.

Every defensive row is a multiple-choice question whose answer follows from MITRE ATT&CK's own records: a technique's
tactics, its mitigations, the telemetry its detection analytics read, and the technique an analytic targets. No model
writes any row. Techniques are split by parent technique, so a held-out technique and its sub-techniques never train:
  python3 projects/triage_rl_qwen35/build_triage_data.py --out-dir <dir>
  python3 projects/triage_rl_qwen35/build_defense_data.py --triage-dir <dir> --attack <enterprise-attack.json> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_triage_data import rows_digest, save_split_dataset, write_jsonl  # noqa: E402
from eval_external import SYSTEM_PROMPT  # noqa: E402

ATTACK_COMMIT = "a8db2f52eb933c9c99060c123e088b3326d3a607"
ATTACK_URL = (
    f"https://raw.githubusercontent.com/mitre-attack/attack-stix-data/{ATTACK_COMMIT}/enterprise-attack/"
    "enterprise-attack.json"
)
ATTACK_SHA256 = ""
SEED = 2026
HOLDOUT_SHARE = 0.15
OPTION_COUNT = 5
DESCRIPTION_CHARS = 1500
# Rows of each kind in the training set, drawn in a fixed order; the held-out set keeps every row it yields.
TRAIN_ROWS = {
    "tactics": 300,
    "mitigations": 300,
    "mitigated_techniques": 150,
    "telemetry": 250,
    "analytic_target": 250,
}
_CITATION_RE = re.compile(r"\s*\(Citation:[^)]*\)")
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_TECHNIQUE_ID_RE = re.compile(r"\s*\(?\bT\d{4}(?:\.\d{3})?\b\)?")


def clean(text: str) -> str:
    """ATT&CK prose without citations, link targets, code tags or technique ids, cut at ``DESCRIPTION_CHARS``."""
    text = _LINK_RE.sub(r"\1", _CITATION_RE.sub("", text)).replace("<code>", "").replace("</code>", "")
    return _TECHNIQUE_ID_RE.sub("", text).strip().strip('"')[:DESCRIPTION_CHARS]


def is_live(obj: dict[str, Any]) -> bool:
    return not obj.get("revoked") and not obj.get("x_mitre_deprecated")


def external_id(obj: dict[str, Any]) -> str:
    return next(ref["external_id"] for ref in obj["external_references"] if ref["source_name"] == "mitre-attack")


def in_holdout(technique_id: str) -> bool:
    """Whether a technique is held out. The parent id decides, so sub-techniques follow their parent."""
    parent = technique_id.split(".")[0]
    return int(hashlib.sha256(f"{SEED}:{parent}".encode()).hexdigest(), 16) % 10_000 < HOLDOUT_SHARE * 10_000


def load_attack(path: Path) -> dict[str, Any]:
    """The live techniques of the bundle with the facts each question is built from."""
    objects = json.loads(path.read_text(encoding="utf-8"))["objects"]
    live = {obj["id"]: obj for obj in objects if is_live(obj)}
    tactic_names = {o["x_mitre_shortname"]: o["name"] for o in live.values() if o["type"] == "x-mitre-tactic"}
    component_names = {o["id"]: o["name"] for o in live.values() if o["type"] == "x-mitre-data-component"}
    techniques = {}
    for obj in live.values():
        if obj["type"] != "attack-pattern":
            continue
        techniques[obj["id"]] = {
            "id": external_id(obj),
            "name": obj["name"],
            "description": clean(obj["description"]),
            "tactics": sorted(tactic_names[phase["phase_name"]] for phase in obj["kill_chain_phases"]),
            "mitigations": set(),
            "telemetry": set(),
            "analytics": [],
        }
    mitigations = {
        o["id"]: {"name": o["name"], "description": clean(o["description"]), "techniques": set()}
        for o in live.values()
        if o["type"] == "course-of-action"
    }
    for rel in live.values():
        if rel["type"] != "relationship" or rel["target_ref"] not in techniques:
            continue
        technique = techniques[rel["target_ref"]]
        if rel["relationship_type"] == "mitigates" and rel["source_ref"] in mitigations:
            technique["mitigations"].add(mitigations[rel["source_ref"]]["name"])
            mitigations[rel["source_ref"]]["techniques"].add(rel["target_ref"])
        elif rel["relationship_type"] == "detects" and rel["source_ref"] in live:
            for analytic_ref in live[rel["source_ref"]].get("x_mitre_analytic_refs", []):
                analytic = live.get(analytic_ref)
                if analytic is None:
                    continue
                technique["analytics"].append(clean(analytic.get("description", "")))
                for source in analytic.get("x_mitre_log_source_references", []):
                    if source["x_mitre_data_component_ref"] in component_names:
                        technique["telemetry"].add(component_names[source["x_mitre_data_component_ref"]])
    return {
        "techniques": dict(sorted(techniques.items(), key=lambda item: item[1]["id"])),
        "mitigations": dict(sorted(mitigations.items(), key=lambda item: item[1]["name"])),
        "tactics": sorted(tactic_names.values()),
        "components": sorted(set(component_names.values())),
    }


def question_row(
    kind: str, key: str, report: str, question: str, correct: list[str], wrong: list[str], rng: random.Random
) -> dict[str, Any]:
    """One multiple-choice row in the chat form the SFT recipe reads. Options are shuffled and lettered."""
    options = [*correct, *wrong]
    rng.shuffle(options)
    letters = "ABCDEFGH"
    listed = "\n".join(f"{letters[i]}. {option}" for i, option in enumerate(options))
    answer = sorted(letters[options.index(option)] for option in correct)
    user = f"Report:\n{report}\n\nQuestion: {question}\nOptions:\n{listed}"
    return {
        "id": f"attack-{kind}-{hashlib.sha256(f'{kind}:{key}'.encode()).hexdigest()[:10]}",
        "scenario_family": f"attack/{kind}",
        "tools": "[]",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": json.dumps({"correct_answers": answer})},
        ],
    }


def pick(rng: random.Random, correct_pool: list[str], wrong_pool: list[str]) -> tuple[list[str], list[str]] | None:
    """One to three correct options and enough wrong ones to fill the list, or ``None`` when either pool is short."""
    if not correct_pool:
        return None
    correct = rng.sample(sorted(correct_pool), min(len(correct_pool), rng.randint(1, 3)))
    wrong_pool = sorted(set(wrong_pool) - set(correct_pool))
    if len(wrong_pool) < OPTION_COUNT - len(correct):
        return None
    return correct, rng.sample(wrong_pool, OPTION_COUNT - len(correct))


def build_rows(attack: dict[str, Any], holdout: bool) -> dict[str, list[dict[str, Any]]]:
    """Every row of each kind for one side of the split, in a fixed order."""
    rng = random.Random(f"defense-{SEED}-{holdout}")
    techniques = {ref: t for ref, t in attack["techniques"].items() if in_holdout(t["id"]) == holdout}
    all_mitigations = [m["name"] for m in attack["mitigations"].values()]
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for technique in techniques.values():
        report = f"{technique['name']}\n\n{technique['description']}"
        family = technique["id"].split(".")[0]
        relatives = [t for t in attack["techniques"].values() if t["id"].split(".")[0] == family]
        if len(technique["tactics"]) <= 3:
            wrong = rng.sample(
                sorted(set(attack["tactics"]) - set(technique["tactics"])), OPTION_COUNT - len(technique["tactics"])
            )
            question = "Which MITRE ATT&CK tactic or tactics does this technique serve?"
            rows["tactics"].append(
                question_row("tactics", technique["id"], report, question, technique["tactics"], wrong, rng)
            )
        related_mitigations = {name for relative in relatives for name in relative["mitigations"]}
        chosen = pick(rng, sorted(technique["mitigations"]), sorted(set(all_mitigations) - related_mitigations))
        if chosen:
            question = "Which of these mitigations does MITRE ATT&CK list for this technique?"
            rows["mitigations"].append(question_row("mitigations", technique["id"], report, question, *chosen, rng))
        related_telemetry = {name for relative in relatives for name in relative["telemetry"]}
        chosen = pick(rng, sorted(technique["telemetry"]), sorted(set(attack["components"]) - related_telemetry))
        if chosen:
            question = (
                "Which of these telemetry sources do MITRE ATT&CK's detection analytics for this technique read?"
            )
            rows["telemetry"].append(question_row("telemetry", technique["id"], report, question, *chosen, rng))
        for index, analytic in enumerate(technique["analytics"]):
            others = sorted({t["name"] for t in attack["techniques"].values() if t["id"].split(".")[0] != family})
            if len(analytic) < 80 or technique["name"].lower() in analytic.lower():
                continue
            question = "Which technique does this detection analytic target?"
            wrong = rng.sample(others, OPTION_COUNT - 1)
            rows["analytic_target"].append(
                question_row(
                    "analytic_target",
                    f"{technique['id']}:{index}",
                    analytic,
                    question,
                    [technique["name"]],
                    wrong,
                    rng,
                )
            )
    names = {ref: t["name"] for ref, t in techniques.items()}
    for mitigation in attack["mitigations"].values():
        addressed = sorted(names[ref] for ref in mitigation["techniques"] if ref in names)
        covered = {attack["techniques"][ref]["name"] for ref in mitigation["techniques"]}
        for draw in range(min(4, len(addressed))):
            chosen = pick(rng, addressed, sorted(set(names.values()) - covered))
            if chosen:
                report = f"{mitigation['name']}\n\n{mitigation['description']}"
                question = "Which of these techniques does MITRE ATT&CK list this mitigation against?"
                rows["mitigated_techniques"].append(
                    question_row(
                        "mitigated_techniques",
                        f"{mitigation['name']}:{draw}:{holdout}",
                        report,
                        question,
                        *chosen,
                        rng,
                    )
                )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--triage-dir", type=Path, required=True, help="Output folder of build_triage_data.py.")
    parser.add_argument("--attack", type=Path, default=None, help="enterprise-attack.json; downloaded when absent.")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    attack_path = args.attack or args.out_dir / "enterprise-attack.json"
    if not attack_path.exists():
        attack_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(ATTACK_URL, attack_path)  # noqa: S310
    digest = hashlib.sha256(attack_path.read_bytes()).hexdigest()
    if ATTACK_SHA256 and digest != ATTACK_SHA256:
        raise SystemExit(f"{attack_path} hashes to {digest}, not the pinned {ATTACK_SHA256}")
    attack = load_attack(attack_path)

    def read(name: str) -> list[dict[str, Any]]:
        return [json.loads(line) for line in (args.triage_dir / name).read_text(encoding="utf-8").splitlines() if line]

    triage_train, triage_dev = read("sft_recovery_train.jsonl"), read("sft_dev.jsonl")
    train_kinds, holdout_kinds = build_rows(attack, holdout=False), build_rows(attack, holdout=True)
    order = random.Random(f"defense-order-{SEED}")
    defense_train = []
    for kind, limit in TRAIN_ROWS.items():
        defense_train += order.sample(train_kinds[kind], min(limit, len(train_kinds[kind])))
    defense_holdout = [row for kind in TRAIN_ROWS for row in holdout_kinds[kind]]
    if {row["id"] for row in defense_train} & {row["id"] for row in defense_holdout}:
        raise SystemExit("a defensive row is on both sides of the split")
    train = [*triage_train, *defense_train]
    order.shuffle(train)

    write_jsonl(args.out_dir / "defense_train.jsonl", defense_train)
    write_jsonl(args.out_dir / "defense_holdout.jsonl", defense_holdout)
    write_jsonl(args.out_dir / "multitask_train.jsonl", train)
    report = {
        "attack_commit": ATTACK_COMMIT,
        "attack_sha256": digest,
        "triage_train_rows": len(triage_train),
        "defense_train_rows": {
            kind: sum(r["scenario_family"] == f"attack/{kind}" for r in defense_train) for kind in TRAIN_ROWS
        },
        "defense_rows_available": {kind: len(train_kinds[kind]) for kind in TRAIN_ROWS},
        "defense_holdout_rows": {kind: len(holdout_kinds[kind]) for kind in TRAIN_ROWS},
        "multitask_train_rows": len(train),
        "multitask_train_digest": rows_digest(train),
        "defense_holdout_digest": rows_digest(defense_holdout),
        "multitask_dataset": save_split_dataset(args.out_dir / "multitask_dataset", train, triage_dev),
    }
    (args.out_dir / "defense_build_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
