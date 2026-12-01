"""Public OSV.dev advisory miner for chronological (<=2024 train vs >=2025 eval) CVE metadata.

Uses only Python stdlib + the public, unauthenticated OSV.dev REST API so contributors
can reproduce real-world CVE grounding without API keys.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path
from typing import Any

OSV_QUERY_URL = "https://api.osv.dev/v1/query"

DEFAULT_PACKAGES = [
    ("PyPI", "pyyaml"),
    ("PyPI", "jinja2"),
    ("PyPI", "lxml"),
    ("PyPI", "requests"),
    ("PyPI", "urllib3"),
    ("PyPI", "pillow"),
    ("PyPI", "starlette"),
    ("PyPI", "werkzeug"),
    ("PyPI", "django"),
    ("PyPI", "aiohttp"),
    ("PyPI", "pyjwt"),
    ("PyPI", "paramiko"),
]


def query_osv(ecosystem: str, package: str, timeout_s: float = 15.0) -> list[dict[str, Any]]:
    body = json.dumps({"package": {"ecosystem": ecosystem, "name": package}}).encode("utf-8")
    req = urllib.request.Request(
        OSV_QUERY_URL,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "defsec-qwen35-halo/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return list(data.get("vulns") or [])


def summarize_vuln(ecosystem: str, package: str, vuln: dict[str, Any]) -> dict[str, Any] | None:
    published = str(vuln.get("published") or "")
    if len(published) < 4:
        return None
    year = int(published[:4])
    aliases = [a for a in (vuln.get("aliases") or []) if str(a).startswith("CVE-")]
    cve_id = aliases[0] if aliases else str(vuln.get("id") or "")
    summary = str(vuln.get("summary") or "").strip()
    if not summary:
        return None
    return {
        "osv_id": vuln.get("id"),
        "cve": cve_id,
        "ecosystem": ecosystem,
        "package": package,
        "published": published,
        "year": year,
        "split": "eval" if year >= 2025 else "train",
        "summary": summary,
        "references": [r.get("url") for r in (vuln.get("references") or []) if r.get("type") in ("ADVISORY", "FIX")][:4],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Mine public OSV.dev advisories with chronological train/eval split.")
    parser.add_argument("--out", type=Path, default=Path("data/defsec_qwen35/osv_advisories.jsonl"))
    args = parser.parse_args()

    records: list[dict[str, Any]] = []
    for eco, pkg in DEFAULT_PACKAGES:
        for vuln in query_osv(eco, pkg):
            item = summarize_vuln(eco, pkg, vuln)
            if item is not None:
                records.append(item)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    train_n = sum(1 for r in records if r["split"] == "train")
    eval_n = sum(1 for r in records if r["split"] == "eval")
    print(json.dumps({"status": "ok", "out": str(args.out), "total": len(records), "train_le_2024": train_n, "eval_ge_2025": eval_n}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
