"""Builds the third multi-task training set: triage replay rows, detection questions and analyst tasks.

The analyst rows are three tasks a defender does on public records, each answered from the record's own label: the
weakness (CWE) behind a vulnerability and its CVSS v3.1 base vector, both as NVD's own analysis gives them, and the
ATT&CK techniques in a description of what a piece of software does. No model writes any row. Every CVE and every
ATT&CK software page that CTIBench scores is left out:
  python3 projects/triage_rl_qwen35/build_analyst_data.py --triage-rows <replay_train.jsonl> --triage-dir <dir> \
      --detection-rows <detection_train.jsonl> --nvd <nvdcve-2.0-2025.json.gz> --cwe <cwec_v4.18.xml> \
      --attack <enterprise-attack.json> --benchmark-dir <CTIBench files> --out-dir <dir>
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
import re
import sys
import xml.etree.ElementTree as ET  # noqa: S405
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from build_defense_data import SEED, clean, external_id, is_live  # noqa: E402
from build_triage_data import rows_digest, save_split_dataset, write_jsonl  # noqa: E402

NVD_FEED = "https://nvd.nist.gov/feeds/json/cve/2.0/nvdcve-2.0-2025.json.gz"
# NVD rewrites the feed daily, so the build reads the copy fetched on 2026-12-11 and refuses any other bytes.
NVD_FEED_SHA256 = "f07e8815681f95511ebe7429e99b0b06e41ea52a7fdf122c56789be1c5cee4ac"
CWE_CATALOGUE = "https://cwe.mitre.org/data/xml/cwec_v4.18.xml.zip"
NVD_SOURCE = "nvd@nist.gov"
# CTIBench files whose records are left out of training: CVE ids and descriptions, and ATT&CK software pages.
BENCHMARK_CVE_FILES = ("cti-rcm.tsv", "cti-rcm-2021.tsv", "cti-vsp.tsv")
BENCHMARK_SOFTWARE_FILE = "cti-ate.tsv"
TRAIN_ROWS = {"cwe": 700, "cvss": 700, "techniques": 350}
DETECTION_ROWS = 600
# No weakness holds more than this many of the CWE rows, so SQL injection does not fill a quarter of them.
ROWS_PER_CWE = 30
# Nor does one exact vector fill the CVSS rows: stored cross-site scripting in plugins shares a single one.
ROWS_PER_VECTOR = 20
NVD_STATUSES = ("Analyzed", "Modified")
NVD_PUBLISHED_YEAR = "2025"
# A record is left out when this share of its eight-word sequences also occurs in a benchmark text.
SHARED_SEQUENCE_SHARE = 0.5
SEQUENCE_WORDS = 8
DESCRIPTION_CHARS = (80, 2000)
PROCEDURES_PER_TEXT = (3, 6)
CWE_PROMPTS = (
    "Which CWE is the root cause of the vulnerability described below? Explain briefly, then give the CWE ID "
    "alone on the last line.\n\nCVE description: {text}",
    "Map this CVE description to the most appropriate CWE. Give a short justification and end with a line that "
    "holds only the CWE ID.\n\n{text}",
    "Read the vulnerability description and name the weakness (CWE) behind it. Finish with the CWE ID on its own "
    "line.\n\nDescription: {text}",
)
CVSS_PROMPTS = (
    "Work out the CVSS v3.1 base metrics for the vulnerability described below. Give the value of each metric "
    "(AV, AC, PR, UI, S, C, I, A), then the CVSS v3.1 vector string on the last line.\n\nCVE description: {text}",
    "Score this vulnerability with CVSS v3.1. List each base metric with its value and end with the vector "
    "string.\n\n{text}",
    "Read the CVE description, decide every CVSS v3.1 base metric and finish with the full vector string on its "
    "own line.\n\nDescription: {text}",
)
TECHNIQUE_PROMPTS = (
    "List the MITRE ATT&CK Enterprise techniques this text describes. Name each one, then give the main technique "
    "IDs on the last line, separated by commas, without sub-technique IDs.\n\nText: {text}",
    "Extract the MITRE ATT&CK Enterprise techniques from the following description and map each to its technique "
    "ID. End with one line holding only the main technique IDs, comma-separated.\n\n{text}",
)
CVSS_METRICS = {
    "AV": ("Attack Vector", {"N": "Network", "A": "Adjacent", "L": "Local", "P": "Physical"}),
    "AC": ("Attack Complexity", {"L": "Low", "H": "High"}),
    "PR": ("Privileges Required", {"N": "None", "L": "Low", "H": "High"}),
    "UI": ("User Interaction", {"N": "None", "R": "Required"}),
    "S": ("Scope", {"U": "Unchanged", "C": "Changed"}),
    "C": ("Confidentiality", {"N": "None", "L": "Low", "H": "High"}),
    "I": ("Integrity", {"N": "None", "L": "Low", "H": "High"}),
    "A": ("Availability", {"N": "None", "L": "Low", "H": "High"}),
}
_CVE_RE = re.compile(r"CVE-\d{4}-\d+")
_CWE_RE = re.compile(r"CWE-\d+")
_SOFTWARE_RE = re.compile(r"/software/(S\d{4})")
_SPACE_RE = re.compile(r"\s+")
_DIGITS_RE = re.compile(r"\d+")
_LABEL_IN_TEXT_RE = re.compile(r"CWE-\d|CVSS:\d")
_VECTOR_RE = re.compile(r"CVSS:3\.1/AV:[NALP]/AC:[LH]/PR:[NLH]/UI:[NR]/S:[UC]/C:[NLH]/I:[NLH]/A:[NLH]")


def normalized(text: str) -> str:
    """Lower-cased text with digits removed, so a version bump of the same advisory compares equal."""
    return _SPACE_RE.sub(" ", _DIGITS_RE.sub("", text)).strip().lower()


def sequences(text: str) -> set[tuple[str, ...]]:
    words = normalized(text).split()
    return {tuple(words[i : i + SEQUENCE_WORDS]) for i in range(len(words) - SEQUENCE_WORDS + 1)}


def shares_benchmark_text(text: str, benchmark: set[tuple[str, ...]]) -> bool:
    own = sequences(text)
    return bool(own) and len(own & benchmark) >= SHARED_SEQUENCE_SHARE * len(own)


def analyst_row(kind: str, key: str, user: str, answer: str) -> dict[str, Any]:
    """One analyst row in the chat form the SFT recipe reads: a request and the answer its record gives."""
    return {
        "id": f"analyst-{kind}-{hashlib.sha256(f'{kind}:{key}'.encode()).hexdigest()[:10]}",
        "scenario_family": f"analyst/{kind}",
        "tools": "[]",
        "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": answer}],
    }


def load_benchmark_exclusions(folder: Path) -> dict[str, set[Any]]:
    """The CVE ids, CVE descriptions, ATT&CK software ids and word sequences CTIBench scores, for exclusion only."""
    csv.field_size_limit(10**9)
    cves, descriptions, software = set(), set(), set()
    cve_sequences, software_sequences = set(), set()
    for name in (*BENCHMARK_CVE_FILES, BENCHMARK_SOFTWARE_FILE):
        with (folder / name).open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                if name == BENCHMARK_SOFTWARE_FILE:
                    software.update(_SOFTWARE_RE.findall(row["URL"]))
                    software_sequences |= sequences(row["Description"])
                else:
                    cves.update(_CVE_RE.findall(row["URL"]))
                    descriptions.add(normalized(row["Description"]))
                    cve_sequences |= sequences(row["Description"])
    if not cves or not software:
        raise SystemExit("the benchmark folder yielded no CVE ids or no software ids to leave out")
    return {
        "cves": cves,
        "descriptions": descriptions,
        "software": software,
        "cve_sequences": cve_sequences,
        "software_sequences": software_sequences,
    }


def load_cwe_names(path: Path) -> dict[str, dict[str, str]]:
    """Each weakness of the CWE catalogue with its name and description."""
    weaknesses = {}
    for element in ET.parse(path).getroot().iter():  # noqa: S314
        if element.tag.rsplit("}", 1)[-1] != "Weakness":
            continue
        description = next((c.text or "" for c in element if c.tag.rsplit("}", 1)[-1] == "Description"), "")
        weaknesses[f"CWE-{element.get('ID')}"] = {
            "name": element.get("Name"),
            "description": _SPACE_RE.sub(" ", description).strip(),
        }
    return weaknesses


def load_nvd(path: Path, excluded: dict[str, set[Any]], weaknesses: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    """The feed's analysed CVEs with NVD's own single CWE and CVSS v3.1 vector, where it gives them."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        feed = json.load(handle)
    records, seen = [], set()
    for entry in feed["vulnerabilities"]:
        cve = entry["cve"]
        text = next((d["value"].strip() for d in cve["descriptions"] if d["lang"] == "en"), "")
        if cve.get("vulnStatus") not in NVD_STATUSES or not DESCRIPTION_CHARS[0] <= len(text) <= DESCRIPTION_CHARS[1]:
            continue
        if cve["id"] in excluded["cves"] or normalized(text) in excluded["descriptions"]:
            continue
        if not cve["published"].startswith(NVD_PUBLISHED_YEAR) or normalized(text) in seen:
            continue
        seen.add(normalized(text))
        if _LABEL_IN_TEXT_RE.search(text) or shares_benchmark_text(text, excluded["cve_sequences"]):
            continue
        cwes = {
            item["value"]
            for weakness in cve.get("weaknesses", [])
            if weakness["source"] == NVD_SOURCE and weakness["type"] == "Primary"
            for item in weakness["description"]
            if item["value"] in weaknesses
        }
        vectors = [
            metric["cvssData"]["vectorString"]
            for metric in cve.get("metrics", {}).get("cvssMetricV31", [])
            if metric["source"] == NVD_SOURCE and metric["type"] == "Primary"
            if _VECTOR_RE.fullmatch(metric["cvssData"]["vectorString"])
        ]
        records.append(
            {
                "id": cve["id"],
                "text": text,
                "cwe": next(iter(cwes)) if len(cwes) == 1 else None,
                "vector": vectors[0] if vectors else None,
            }
        )
    return sorted(records, key=lambda record: record["id"])


def load_software(path: Path, excluded: dict[str, set[Any]]) -> list[dict[str, Any]]:
    """Each live ATT&CK software object CTIBench does not score, with the procedures recorded for it."""
    objects = [obj for obj in json.loads(path.read_text(encoding="utf-8"))["objects"] if is_live(obj)]
    by_id = {obj["id"]: obj for obj in objects}
    techniques = {obj["id"]: external_id(obj) for obj in objects if obj["type"] == "attack-pattern"}
    names = {external_id(obj): obj["name"] for obj in objects if obj["type"] == "attack-pattern"}
    procedures = defaultdict(list)
    for rel in objects:
        if rel["type"] != "relationship" or rel["relationship_type"] != "uses":
            continue
        source = by_id.get(rel["source_ref"])
        if source is None or source["type"] not in ("malware", "tool") or rel["target_ref"] not in techniques:
            continue
        text = clean(rel.get("description", ""))
        if text and not sequences(text) & excluded["software_sequences"]:
            main = techniques[rel["target_ref"]].split(".")[0]
            procedures[source["id"]].append({"text": text, "technique": main, "name": names[main]})
    software = []
    for stix_id, items in procedures.items():
        software_id = external_id(by_id[stix_id])
        if software_id not in excluded["software"]:
            software.append({"id": software_id, "procedures": sorted(items, key=lambda item: item["text"])})
    return sorted(software, key=lambda item: item["id"])


def cwe_answer(cwe: str, weakness: dict[str, str]) -> str:
    first_sentence = weakness["description"].split(". ")[0].rstrip(".")
    return f"The description matches {cwe} ({weakness['name']}): {first_sentence}.\n{cwe}"


def cvss_answer(vector: str) -> str:
    values = dict(part.split(":") for part in vector.split("/")[1:])
    lines = [
        f"{label} ({key}): {options[values[key]]} ({values[key]})" for key, (label, options) in CVSS_METRICS.items()
    ]
    return "\n".join([*lines, vector])


def build_rows(
    records: list[dict[str, Any]], weaknesses: dict[str, dict[str, str]], software: list[dict[str, Any]]
) -> dict[str, list[dict[str, Any]]]:
    """The training rows of each analyst task, sampled with the build's fixed seed."""
    rng = random.Random(f"analyst-{SEED}")
    rows: dict[str, list[dict[str, Any]]] = {kind: [] for kind in TRAIN_ROWS}

    labelled = [record for record in records if record["cwe"]]
    rng.shuffle(labelled)
    per_cwe: Counter[str] = Counter()
    for record in labelled:
        if len(rows["cwe"]) == TRAIN_ROWS["cwe"]:
            break
        if per_cwe[record["cwe"]] == ROWS_PER_CWE:
            continue
        per_cwe[record["cwe"]] += 1
        prompt = rng.choice(CWE_PROMPTS).format(text=record["text"])
        rows["cwe"].append(
            analyst_row("cwe", record["id"], prompt, cwe_answer(record["cwe"], weaknesses[record["cwe"]]))
        )

    scored = [record for record in records if record["vector"]]
    rng.shuffle(scored)
    per_vector: Counter[str] = Counter()
    for record in scored:
        if len(rows["cvss"]) == TRAIN_ROWS["cvss"]:
            break
        if per_vector[record["vector"]] == ROWS_PER_VECTOR:
            continue
        per_vector[record["vector"]] += 1
        prompt = rng.choice(CVSS_PROMPTS).format(text=record["text"])
        rows["cvss"].append(analyst_row("cvss", record["id"], prompt, cvss_answer(record["vector"])))

    eligible = [item for item in software if len(item["procedures"]) >= PROCEDURES_PER_TEXT[0]]
    for item in rng.sample(eligible, min(TRAIN_ROWS["techniques"], len(eligible))):
        count = min(len(item["procedures"]), rng.randint(*PROCEDURES_PER_TEXT))
        chosen = rng.sample(item["procedures"], count)
        found = list(dict.fromkeys((p["technique"], p["name"]) for p in chosen))
        text = " ".join(p["text"] for p in chosen)
        answer = "\n".join([*(f"{tid} {name}" for tid, name in found), ", ".join(tid for tid, _ in found)])
        prompt = rng.choice(TECHNIQUE_PROMPTS).format(text=text)
        rows["techniques"].append(analyst_row("techniques", item["id"], prompt, answer))
    return rows


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--triage-rows", type=Path, required=True, help="The triage rows to train on, as JSONL.")
    parser.add_argument("--triage-copies", type=int, default=1, help="Times each triage row appears in the set.")
    parser.add_argument("--triage-dir", type=Path, required=True, help="Output folder of build_triage_data.py.")
    parser.add_argument("--detection-rows", type=Path, required=True, help="detection_train.jsonl of the second set.")
    parser.add_argument("--nvd", type=Path, required=True, help=f"The yearly feed from {NVD_FEED}.")
    parser.add_argument("--cwe", type=Path, required=True, help=f"The XML inside {CWE_CATALOGUE}.")
    parser.add_argument("--attack", type=Path, required=True, help="The enterprise-attack.json the first set used.")
    parser.add_argument("--benchmark-dir", type=Path, required=True, help="CTIBench's files, read for exclusion only.")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    if hashlib.sha256(args.nvd.read_bytes()).hexdigest() != NVD_FEED_SHA256:
        raise SystemExit(f"{args.nvd} is not the feed this build pins (sha256 {NVD_FEED_SHA256})")
    excluded = load_benchmark_exclusions(args.benchmark_dir)
    weaknesses = load_cwe_names(args.cwe)
    records = load_nvd(args.nvd, excluded, weaknesses)
    software = load_software(args.attack, excluded)
    kinds = build_rows(records, weaknesses, software)
    analyst_train = [row for kind in TRAIN_ROWS for row in kinds[kind]]
    for row in kinds["cwe"]:
        if len(set(_CWE_RE.findall(row["messages"][1]["content"]))) != 1:
            raise SystemExit(f"{row['id']}: the answer names more than one CWE")

    order = random.Random(f"analyst-order-{SEED}")
    detection_rows = read_jsonl(args.detection_rows)
    detection_train = order.sample(detection_rows, min(DETECTION_ROWS, len(detection_rows)))
    triage_rows = read_jsonl(args.triage_rows)
    triage_train = [{**row, "id": f"{row['id']}#{copy}"} for copy in range(args.triage_copies) for row in triage_rows]
    train = [*triage_train, *detection_train, *analyst_train]
    if len({row["id"] for row in train}) != len(train):
        raise SystemExit("two training rows share an id")
    order.shuffle(train)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "analyst_train.jsonl", analyst_train)
    write_jsonl(args.out_dir / "multitask3_train.jsonl", train)
    cwe_rows = Counter(row["messages"][1]["content"].rsplit("\n", 1)[-1] for row in kinds["cwe"])
    report = {
        "nvd_feed": NVD_FEED,
        "nvd_feed_sha256": NVD_FEED_SHA256,
        "cwe_catalogue": CWE_CATALOGUE,
        "cwe_catalogue_sha256": hashlib.sha256(args.cwe.read_bytes()).hexdigest(),
        "attack_sha256": hashlib.sha256(args.attack.read_bytes()).hexdigest(),
        "benchmark_records_left_out": {name: len(values) for name, values in excluded.items()},
        "nvd_records_usable": len(records),
        "nvd_records_with_one_cwe": sum(record["cwe"] is not None for record in records),
        "nvd_records_with_vector": sum(record["vector"] is not None for record in records),
        "software_usable": len(software),
        "analyst_train_rows": {kind: len(kinds[kind]) for kind in TRAIN_ROWS},
        "distinct_cwes_in_rows": len(cwe_rows),
        "distinct_vectors_in_rows": len({row["messages"][1]["content"].rsplit("\n", 1)[-1] for row in kinds["cvss"]}),
        "detection_train_rows": len(detection_train),
        "triage_rows": len(triage_rows),
        "triage_copies": args.triage_copies,
        "triage_rows_digest": rows_digest(triage_rows),
        "analyst_train_digest": rows_digest(analyst_train),
        "multitask3_train_rows": len(train),
        "multitask3_train_digest": rows_digest(train),
        "multitask3_dataset": save_split_dataset(
            args.out_dir / "multitask3_dataset", train, read_jsonl(args.triage_dir / "sft_dev.jsonl")
        ),
    }
    (args.out_dir / "analyst_build_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
