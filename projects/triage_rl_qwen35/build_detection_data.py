"""Builds the second multi-task training set: triage rows and questions from open detection content.

Every added row is a multiple-choice question whose answer is a fact the source itself records: the Sigma rule that
fires on a recorded event, the ATT&CK techniques a Sigma or Splunk detection is tagged with, and the D3FEND technique a definition belongs to. No model writes any row. Each source is split
by its own record id, so a held-out rule, detection or technique never trains:
  python3 projects/triage_rl_qwen35/build_detection_data.py --triage-rows <replay_train.jsonl> --triage-dir <dir> \
      --attack <enterprise-attack.json> --sigma <sigma checkout> --splunk <security_content checkout> \
      --d3fend <d3fend.json> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_defense_data import OPTION_COUNT, SEED, load_attack, pick, question_row  # noqa: E402
from build_triage_data import rows_digest, save_split_dataset, write_jsonl  # noqa: E402

SIGMA_COMMIT = "97a340da810a1dc0a0f937caf462c912a9923528"
SPLUNK_COMMIT = "7c6daddb03713973fcccb614d50c1715a9fef363"
D3FEND_VERSION = "1.6.0"
HOLDOUT_SHARE = 0.15
EVENT_CHARS = 3000
TEXT_CHARS = 6000
# Rows of each kind in the training set; the held-out set keeps every row it yields.
TRAIN_ROWS = {
    "event_rule": 300,
    "event_technique": 200,
    "sigma_technique": 250,
    "splunk_technique": 250,
    "d3fend_technique": 120,
}
_TECHNIQUE_TAG_RE = re.compile(r"^attack\.(t\d{4}(?:\.\d{3})?)$")
# Sysmon's RuleName names the technique its own configuration matched, which would give the answer away.
_EVENT_DROPPED_FIELDS = ("RuleName",)


def in_holdout(source: str, record_id: str) -> bool:
    digest = hashlib.sha256(f"{SEED}:{source}:{record_id}".encode()).hexdigest()
    return int(digest, 16) % 10_000 < HOLDOUT_SHARE * 10_000


def read_yaml(path: Path) -> dict[str, Any] | None:
    loaded = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace"))
    return loaded if isinstance(loaded, dict) else None


def technique_names(attack: dict[str, Any]) -> dict[str, str]:
    return {t["id"]: t["name"] for t in attack["techniques"].values()}


def load_sigma(root: Path, names: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Sigma rules by id, each with the names of the live ATT&CK techniques it is tagged with."""
    rules = {}
    for path in sorted(root.glob("rules*/**/*.yml")):
        rule = read_yaml(path)
        if not rule or "detection" not in rule or "id" not in rule:
            continue
        tagged = [_TECHNIQUE_TAG_RE.match(str(tag)) for tag in rule.get("tags") or []]
        rules[str(rule["id"])] = {
            "id": str(rule["id"]),
            "title": str(rule["title"]),
            "author": str(rule.get("author", "")),
            "description": str(rule.get("description", "")).strip(),
            "logsource": rule.get("logsource") or {},
            "detection": yaml.safe_dump(rule["detection"], sort_keys=False, width=1000)[:TEXT_CHARS],
            "techniques": sorted({names[m.group(1).upper()] for m in tagged if m and m.group(1).upper() in names}),
        }
    return rules


def load_events(root: Path, rules: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Recorded events from Sigma's regression data, each with the rule that fires on it."""
    events = []
    for info_path in sorted((root / "regression_data").glob("**/info.yml")):
        info = read_yaml(info_path) or {}
        metadata = info.get("rule_metadata") or []
        if len(metadata) != 1 or str(metadata[0]["id"]) not in rules:
            continue
        for event_path in sorted(info_path.parent.glob("*.json")):
            # A file can hold several events; the first is the one the rule's test names.
            event = json.JSONDecoder().raw_decode(event_path.read_text(encoding="utf-8-sig").lstrip())[0]
            event = event.get("Event", {}) if isinstance(event, dict) else {}
            data = event.get("EventData")
            if not isinstance(data, dict):
                continue
            system = event.get("System", {})
            record = {
                "Channel": system.get("Channel"),
                "EventID": system.get("EventID"),
                **{key: value for key, value in data.items() if key not in _EVENT_DROPPED_FIELDS},
            }
            events.append(
                {
                    "rule": rules[str(metadata[0]["id"])],
                    "key": event_path.stem,
                    "text": json.dumps(record, indent=1, default=str)[:EVENT_CHARS],
                }
            )
    return events


def load_splunk(root: Path, names: dict[str, str]) -> dict[str, dict[str, Any]]:
    """Splunk detections by name with the names of the live ATT&CK techniques each is mapped to."""
    detections = {}
    for path in sorted((root / "detections").glob("**/*.yml")):
        detection = read_yaml(path)
        if not detection or detection.get("status") == "deprecated" or "search" not in detection:
            continue
        detections[str(detection["name"])] = {
            "id": str(detection["id"]),
            "name": str(detection["name"]),
            "description": str(detection.get("description", "")).strip(),
            "search": str(detection["search"])[:TEXT_CHARS],
            "techniques": sorted({names[t] for t in detection.get("mitre_attack_id") or [] if t in names}),
        }
    return detections


def load_d3fend(path: Path) -> list[dict[str, str]]:
    """D3FEND defensive techniques that carry a definition, with the name removed from the text shown."""
    techniques = []
    for node in json.loads(path.read_text(encoding="utf-8"))["@graph"]:
        identifier, name, definition = node.get("d3f:d3fend-id"), node.get("rdfs:label"), node.get("d3f:definition")
        if not (isinstance(identifier, str) and identifier.startswith("D3-") and isinstance(name, str)):
            continue
        if not isinstance(definition, str) or len(definition) < 60:
            continue
        article = node.get("d3f:kb-article")
        text = f"{definition}\n\n{article if isinstance(article, str) else ''}".strip()[:TEXT_CHARS]
        techniques.append(
            {"id": identifier, "name": name, "text": re.sub(re.escape(name), "this technique", text, flags=re.I)}
        )
    return sorted(techniques, key=lambda t: t["id"])


def build_rows(sources: dict[str, Any], holdout: bool) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    """Every row of each kind for one side of the split, in a fixed order, and the credit each Sigma row owes."""
    rng = random.Random(f"detection-{SEED}-{holdout}")
    rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    credits: dict[str, Any] = {}
    all_techniques = sorted(sources["names"].values())

    def add(kind: str, key: str, report: str, question: str, chosen: Any, sigma_rule: dict[str, Any] | None = None):
        if chosen is None:
            return
        row = question_row(kind, key, report, question, *chosen, rng)
        row["id"] = row["id"].replace("attack-", "detect-", 1)
        row["scenario_family"] = f"detect/{kind}"
        rows[kind].append(row)
        if sigma_rule is not None:
            credits[row["id"]] = {k: sigma_rule[k] for k in ("id", "title", "author")}

    event_titles = sorted({event["rule"]["title"] for event in sources["events"]})
    for event in sources["events"]:
        rule = event["rule"]
        if in_holdout("sigma", rule["id"]) != holdout:
            continue
        wrong = rng.sample([title for title in event_titles if title != rule["title"]], OPTION_COUNT - 1)
        question = "Which of these detection rules fires on this event?"
        add("event_rule", event["key"], event["text"], question, ([rule["title"]], wrong), rule)
        question = "Which MITRE ATT&CK technique or techniques does the activity in this event show?"
        add(
            "event_technique",
            event["key"],
            event["text"],
            question,
            pick(rng, rule["techniques"], all_techniques),
            rule,
        )

    with_events = {event["rule"]["id"] for event in sources["events"]}
    for rule in sources["sigma"].values():
        if in_holdout("sigma", rule["id"]) != holdout or rule["id"] in with_events or len(rule["description"]) < 60:
            continue
        report = f"Log source: {json.dumps(rule['logsource'])}\n\nDetection logic:\n{rule['detection']}"
        question = "Which MITRE ATT&CK technique or techniques is this detection written for?"
        add("sigma_technique", rule["id"], report, question, pick(rng, rule["techniques"], all_techniques), rule)

    for detection in sources["splunk"].values():
        if in_holdout("splunk", detection["id"]) != holdout:
            continue
        report = f"{detection['description']}\n\nSearch:\n{detection['search']}"
        question = "Which MITRE ATT&CK technique or techniques is this detection mapped to?"
        add("splunk_technique", detection["id"], report, question, pick(rng, detection["techniques"], all_techniques))

    d3fend_names = [technique["name"] for technique in sources["d3fend"]]
    for technique in sources["d3fend"]:
        if in_holdout("d3fend", technique["id"]) != holdout:
            continue
        wrong = rng.sample([name for name in d3fend_names if name != technique["name"]], OPTION_COUNT - 1)
        question = "Which MITRE D3FEND defensive technique does this text define?"
        add("d3fend_technique", technique["id"], technique["text"], question, ([technique["name"]], wrong))
    return rows, credits


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--triage-rows", type=Path, required=True, help="The triage rows to train on, as JSONL.")
    parser.add_argument("--triage-copies", type=int, default=1, help="Times each triage row appears in the set.")
    parser.add_argument("--triage-dir", type=Path, required=True, help="Output folder of build_triage_data.py.")
    parser.add_argument("--attack", type=Path, required=True, help="The enterprise-attack.json the first set used.")
    parser.add_argument("--sigma", type=Path, required=True, help=f"SigmaHQ/sigma at {SIGMA_COMMIT}.")
    parser.add_argument("--splunk", type=Path, required=True, help=f"splunk/security_content at {SPLUNK_COMMIT}.")
    parser.add_argument("--d3fend", type=Path, required=True, help=f"d3fend.json of D3FEND {D3FEND_VERSION}.")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    names = technique_names(load_attack(args.attack))
    sigma = load_sigma(args.sigma, names)
    sources = {
        "names": names,
        "sigma": sigma,
        "events": load_events(args.sigma, sigma),
        "splunk": load_splunk(args.splunk, names),
        "d3fend": load_d3fend(args.d3fend),
    }
    (train_kinds, train_credits), (holdout_kinds, _) = build_rows(sources, False), build_rows(sources, True)

    order = random.Random(f"detection-order-{SEED}")
    detection_train = []
    for kind, limit in TRAIN_ROWS.items():
        detection_train += order.sample(train_kinds[kind], min(limit, len(train_kinds[kind])))
    detection_holdout = [row for kind in TRAIN_ROWS for row in holdout_kinds[kind]]
    if {row["id"] for row in detection_train} & {row["id"] for row in detection_holdout}:
        raise SystemExit("a detection row is on both sides of the split")
    triage_rows = read_jsonl(args.triage_rows)
    triage_train = [{**row, "id": f"{row['id']}#{copy}"} for copy in range(args.triage_copies) for row in triage_rows]
    triage_dev = read_jsonl(args.triage_dir / "sft_dev.jsonl")
    train = [*triage_train, *detection_train]
    order.shuffle(train)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "detection_train.jsonl", detection_train)
    write_jsonl(args.out_dir / "detection_holdout.jsonl", detection_holdout)
    write_jsonl(args.out_dir / "multitask2_train.jsonl", train)
    used = {row["id"] for row in detection_train}
    credit = {row_id: rule for row_id, rule in sorted(train_credits.items()) if row_id in used}
    (args.out_dir / "sigma_credits.json").write_text(json.dumps(credit, indent=1) + "\n", encoding="utf-8")
    report = {
        "sigma_commit": SIGMA_COMMIT,
        "splunk_commit": SPLUNK_COMMIT,
        "d3fend_version": D3FEND_VERSION,
        "d3fend_sha256": hashlib.sha256(args.d3fend.read_bytes()).hexdigest(),
        "triage_rows": len(triage_rows),
        "triage_copies": args.triage_copies,
        "triage_rows_digest": rows_digest(triage_rows),
        "detection_train_rows": {
            kind: sum(r["scenario_family"] == f"detect/{kind}" for r in detection_train) for kind in TRAIN_ROWS
        },
        "detection_rows_available": {kind: len(train_kinds[kind]) for kind in TRAIN_ROWS},
        "detection_holdout_rows": {kind: len(holdout_kinds[kind]) for kind in TRAIN_ROWS},
        "sigma_rows_credited": len(credit),
        "multitask2_train_rows": len(train),
        "multitask2_train_digest": rows_digest(train),
        "detection_holdout_digest": rows_digest(detection_holdout),
        "multitask2_dataset": save_split_dataset(args.out_dir / "multitask2_dataset", train, triage_dev),
    }
    (args.out_dir / "detection_build_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
