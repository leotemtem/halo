"""Snapshot of the PyPI advisory records the reachability corpus is built on: for each curated (package, CVE), the
advisory text, its fixed releases, and releases found affected or fixed by asking PyPI about each one.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

PYPI_URL = "https://pypi.org/pypi"
USER_AGENT = "advisory-snapshot/1.0"
REQUEST_BUDGET = 300
NEIGHBOURS_PER_FIX = 2
SNAPSHOT_PATH = Path(__file__).resolve().parent / "advisories.json"

# (split, package, CVE, a release to read the advisory from)
CURATED_ADVISORIES = (
    ("train", "PyYAML", "CVE-2020-1747", "5.3"),
    ("train", "PyYAML", "CVE-2020-14343", "5.3"),
    ("train", "PyJWT", "CVE-2022-29217", "2.3.0"),
    ("train", "lxml", "CVE-2021-28957", "4.6.2"),
    ("train", "Django", "CVE-2022-34265", "3.2"),
    ("train", "aiohttp", "CVE-2023-49082", "3.8.5"),
    ("train", "aiohttp", "CVE-2023-49081", "3.8.5"),
    ("train", "sqlparse", "CVE-2021-32839", "0.4.1"),
    ("train", "bleach", "CVE-2020-6816", "3.1.0"),
    ("train", "bleach", "CVE-2020-6817", "3.1.0"),
    ("train", "bleach", "CVE-2021-23980", "3.1.0"),
    ("train", "nltk", "CVE-2021-43854", "3.6.5"),
    ("train", "httplib2", "CVE-2020-11078", "0.17.0"),
    ("train", "oauthlib", "CVE-2022-36087", "3.2.0"),
    ("eval", "idna", "CVE-2024-3651", "3.6"),
    ("eval", "idna", "CVE-2026-45409", "3.6"),
    ("eval", "pypdf", "CVE-2026-22690", "3.8.1"),
    ("eval", "urllib3", "CVE-2026-21441", "1.26.4"),
    ("eval", "Pillow", "CVE-2026-112901", "8.0.0"),
    ("eval", "lxml", "CVE-2026-41066", "4.6.2"),
    ("eval", "sqlparse", "CVE-2026-84305", "0.4.1"),
    ("eval", "Django", "CVE-2024-27351", "3.2"),
)

# Pins that fill a requirements excerpt around the advisory's package; each is checked to exist.
CONTEXT_PINS = (
    ("flask", "2.3.3"),
    ("fastapi", "0.110.0"),
    ("click", "8.1.7"),
    ("celery", "5.3.6"),
    ("gunicorn", "21.2.0"),
    ("uvicorn", "0.29.0"),
    ("pydantic", "2.6.4"),
    ("redis", "5.0.3"),
    ("structlog", "24.1.0"),
    ("python-dotenv", "1.0.1"),
    ("SQLAlchemy", "2.0.29"),
    ("psycopg2-binary", "2.9.9"),
    ("boto3", "1.34.84"),
    ("httpx", "0.27.0"),
    ("tenacity", "8.2.3"),
    ("sentry-sdk", "1.45.0"),
)

_FINAL_RELEASE_RE = re.compile(r"\d+(\.\d+){0,3}")


class PyPIClient:
    """Reads PyPI's JSON API, at most ``REQUEST_BUDGET`` requests, with an optional on-disk cache of the two fields
    the snapshot uses.
    """

    def __init__(self, cache_dir: Path | None) -> None:
        self.cache_dir = cache_dir
        self.requests_sent = 0

    def release_versions(self, package: str) -> list[str]:
        """Final releases that still have files, oldest first."""
        cached = self._read_cache(package, "_index")
        if cached is None:
            document = self._fetch(f"{PYPI_URL}/{package}/json")
            if document is None:
                raise LookupError(f"PyPI has no project {package!r}")
            cached = [version for version, files in document["releases"].items() if files]
            self._write_cache(package, "_index", cached)
        finals = [version for version in cached if _FINAL_RELEASE_RE.fullmatch(version)]
        return sorted(finals, key=version_key)

    def vulnerabilities(self, package: str, version: str) -> list[dict[str, Any]] | None:
        """The advisory records PyPI lists for one release, or ``None`` when the release does not exist."""
        cached = self._read_cache(package, version)
        if cached is None:
            document = self._fetch(f"{PYPI_URL}/{package}/{version}/json")
            cached = {"error": 404} if document is None else document.get("vulnerabilities", [])
            self._write_cache(package, version, cached)
        return None if isinstance(cached, dict) else cached

    def _fetch(self, url: str) -> dict[str, Any] | None:
        if self.requests_sent >= REQUEST_BUDGET:
            raise RuntimeError(f"request budget of {REQUEST_BUDGET} exhausted before {url}")
        self.requests_sent += 1
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                document = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            raise
        time.sleep(0.2)
        return document

    def _cache_file(self, package: str, name: str) -> Path | None:
        return self.cache_dir / package.lower() / f"{name}.json" if self.cache_dir else None

    def _read_cache(self, package: str, name: str) -> Any:
        path = self._cache_file(package, name)
        return json.loads(path.read_text(encoding="utf-8")) if path and path.exists() else None

    def _write_cache(self, package: str, name: str, value: Any) -> None:
        path = self._cache_file(package, name)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(value), encoding="utf-8")


def version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _records_for(records: list[dict[str, Any]], cve: str) -> list[dict[str, Any]]:
    return [r for r in records if cve in (r["id"], *r.get("aliases", ())) and not r.get("withdrawn")]


def _probe_versions(releases: list[str], fixed_in: list[str]) -> list[str]:
    """The releases just below and just above each fixed release, the fixed releases and the newest release."""
    wanted = {releases[-1]}
    for fixed in fixed_in:
        key = version_key(fixed)
        below = [v for v in releases if version_key(v) < key][-NEIGHBOURS_PER_FIX:]
        above = [v for v in releases if version_key(v) > key][:1]
        wanted.update([*below, *above, *([fixed] if fixed in releases else [])])
    return sorted(wanted, key=version_key)


def snapshot_advisory(client: PyPIClient, split: str, package: str, cve: str, probe: str) -> dict[str, Any]:
    """One snapshot entry. Raises ``LookupError`` when PyPI does not list ``cve`` for ``probe``."""
    records = _records_for(client.vulnerabilities(package, probe) or [], cve)
    if not records:
        raise LookupError(f"PyPI lists no {cve} record for {package}=={probe}")
    fixed_in = sorted({v for record in records for v in record.get("fixed_in", [])}, key=version_key)
    affected, fixed = [probe], []
    for version in _probe_versions(client.release_versions(package), fixed_in):
        listed = client.vulnerabilities(package, version)
        if listed is None or version == probe:
            continue
        (affected if _records_for(listed, cve) else fixed).append(version)
    return {
        "cve": cve,
        "split": split,
        "package": package,
        "aliases": sorted({alias for r in records for alias in (r["id"], *r.get("aliases", ()))} - {cve}),
        "fixed_in": fixed_in,
        "verified_affected": sorted(affected, key=version_key),
        "verified_fixed": sorted(fixed, key=version_key),
        "records": [
            {"id": r["id"], "link": r["link"], "fixed_in": r.get("fixed_in", []), "details": r.get("details") or ""}
            for r in sorted(records, key=lambda r: r["id"])
        ],
    }


def build_snapshot(client: PyPIClient) -> dict[str, Any]:
    advisories = [snapshot_advisory(client, *entry) for entry in CURATED_ADVISORIES]
    missing = [f"{name}=={version}" for name, version in CONTEXT_PINS if client.vulnerabilities(name, version) is None]
    if missing:
        raise LookupError(f"context pins that are not PyPI releases: {missing}")
    return {
        "source": f"{PYPI_URL}/<package>/<version>/json",
        "advisories": advisories,
        "context_pins": [{"package": name, "version": version} for name, version in CONTEXT_PINS],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Write the advisory snapshot the reachability corpus reads.")
    parser.add_argument("--out", type=Path, default=SNAPSHOT_PATH)
    parser.add_argument("--cache-dir", type=Path, default=None, help="Reuse PyPI answers saved by an earlier run.")
    args = parser.parse_args()

    client = PyPIClient(args.cache_dir)
    snapshot = build_snapshot(client)
    args.out.write_text(json.dumps(snapshot, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {
        "out": str(args.out),
        "advisories": len(snapshot["advisories"]),
        "requests_sent": client.requests_sent,
        "without_verified_fix": [a["cve"] for a in snapshot["advisories"] if not a["verified_fixed"]],
    }
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
