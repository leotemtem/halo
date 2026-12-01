"""Security-patch cases: one TOML file per vulnerable program under ``cases/patch/<split>/``, rendered into a prompt
with its gold patch, plus the alternative and broken patches that prove its tests tell a fix from a non-fix.
"""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from graders import run_patch_tests

CASES_DIR = Path(__file__).resolve().parent / "cases" / "patch"
SPLITS = ("train", "eval")
PROMPT_TIERS = ("scanner", "symptom", "audit")
MIN_ALT_VALID = 2
MIN_AUTHORED_BAD = 2
SYSTEM_PROMPT = (
    "You are a defensive application-security engineer. Fix the security vulnerability in the Python module you "
    "are given with the smallest change that closes it, and keep every other behavior of the module. Use the "
    "standard library only. Name the weakness as a CWE id. Reply ONLY with a single JSON object matching: "
    '{"cwe_id": "CWE-...", "fix_summary": string, "patched_code": string}, where patched_code is the whole module.'
)

_TEXT_KEYS = ("summary", "scanner_report", "symptom_report", "fix_summary")
_CODE_KEYS = ("vulnerable", "fixed", "functional_tests", "security_tests")
_REQUIRED_KEYS = frozenset({"cwe", "acceptable_cwes", "module_name", "alt_valid", "bad", *_TEXT_KEYS, *_CODE_KEYS})
_OPTIONAL_KEYS = frozenset({"structural_reason"})
_STRUCTURAL_TEST_RE = re.compile(r"\b(ast|inspect|tokenize|dis)\b")
_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]{4,}")
_TIER_HEADINGS = {
    "scanner": "## Finding",
    "symptom": "## Report from a user",
    "audit": "## Request",
}


@dataclass(frozen=True)
class CandidatePatch:
    kind: str
    fix_summary: str
    code: str


@dataclass(frozen=True)
class PatchSpec:
    spec_id: str
    split: str
    cwe: str
    acceptable_cwes: tuple[str, ...]
    module_name: str
    summary: str
    scanner_report: str
    symptom_report: str
    fix_summary: str
    vulnerable: str
    fixed: str
    functional_tests: str
    security_tests: str
    alt_valid: tuple[CandidatePatch, ...]
    bad: tuple[CandidatePatch, ...]
    structural_reason: str | None


def _block(text: str) -> str:
    return text.strip("\n") + "\n"


def _candidates(entries: Any, path: Path, table: str) -> tuple[CandidatePatch, ...]:
    patches = []
    for entry in entries:
        if set(entry) != {"kind", "fix_summary", "code"}:
            raise ValueError(f"{path}: every [[{table}]] entry needs exactly kind, fix_summary and code")
        patches.append(CandidatePatch(entry["kind"], entry["fix_summary"].strip(), _block(entry["code"])))
    return tuple(patches)


def load_patch_spec(path: Path, split: str) -> PatchSpec:
    """One case file. Raises on a missing or unknown key, so a misspelled field cannot drop a check without a word."""
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    missing, unknown = _REQUIRED_KEYS - set(raw), set(raw) - _REQUIRED_KEYS - _OPTIONAL_KEYS
    if missing or unknown:
        raise ValueError(f"{path}: missing keys {sorted(missing)}, unknown keys {sorted(unknown)}")
    vulnerable = _block(raw["vulnerable"])
    unchanged = CandidatePatch("unchanged", "No change needed.", vulnerable)
    return PatchSpec(
        spec_id=path.stem,
        split=split,
        cwe=raw["cwe"],
        acceptable_cwes=tuple(raw["acceptable_cwes"]),
        module_name=raw["module_name"],
        summary=raw["summary"].strip(),
        scanner_report=raw["scanner_report"].strip(),
        symptom_report=raw["symptom_report"].strip(),
        fix_summary=raw["fix_summary"].strip(),
        vulnerable=vulnerable,
        fixed=_block(raw["fixed"]),
        functional_tests=_block(raw["functional_tests"]),
        security_tests=_block(raw["security_tests"]),
        alt_valid=_candidates(raw["alt_valid"], path, "alt_valid"),
        bad=(unchanged, *_candidates(raw["bad"], path, "bad")),
        structural_reason=raw.get("structural_reason"),
    )


def load_patch_specs() -> list[PatchSpec]:
    """Every case file, train first, each split in file-name order."""
    specs = [load_patch_spec(path, split) for split in SPLITS for path in sorted((CASES_DIR / split).glob("*.toml"))]
    names = [spec.spec_id for spec in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"Patch case names repeat across splits: {sorted({n for n in names if names.count(n) > 1})}")
    return specs


def _ground_truth(spec: PatchSpec) -> dict[str, Any]:
    return {
        "module_name": spec.module_name,
        "vulnerable_code": spec.vulnerable,
        "functional_tests": spec.functional_tests,
        "security_tests": spec.security_tests,
        "cwe_id": spec.cwe,
        "acceptable_cwes": list(spec.acceptable_cwes),
    }


def verify_patch_spec(spec: PatchSpec) -> None:
    """Raises unless the case's tests separate fixes from non-fixes: the vulnerable module keeps its behavior and
    fails the security tests, the gold patch and every alternative fix pass both suites, and every broken patch fails
    one. Also refuses a prompt text that names something only the fix contains.
    """
    where = f"patch case {spec.split}/{spec.spec_id}"
    if spec.cwe not in spec.acceptable_cwes:
        raise ValueError(f"{where}: cwe {spec.cwe} is not in acceptable_cwes")
    if len(spec.alt_valid) < MIN_ALT_VALID or len(spec.bad) - 1 < MIN_AUTHORED_BAD:
        raise ValueError(f"{where}: needs at least {MIN_ALT_VALID} alt_valid and {MIN_AUTHORED_BAD} bad patches")
    if bool(_STRUCTURAL_TEST_RE.search(spec.security_tests)) != (spec.structural_reason is not None):
        raise ValueError(
            f"{where}: security tests that read the source (ast, inspect) need structural_reason saying why behavior "
            f"cannot show the flaw, and a case with structural_reason must use such a test"
        )
    fix_only = set(_IDENTIFIER_RE.findall(spec.fixed)) - set(_IDENTIFIER_RE.findall(spec.vulnerable))
    for key in ("summary", "scanner_report", "symptom_report"):
        leaked = fix_only & set(_IDENTIFIER_RE.findall(getattr(spec, key)))
        if leaked:
            raise ValueError(f"{where}: {key} names {sorted(leaked)}, which only the fixed module contains")

    truth = _ground_truth(spec)
    base = run_patch_tests(truth, spec.vulnerable)
    if not base["functional_ok"]:
        raise AssertionError(f"{where}: vulnerable module fails its functional tests: {base['functional_msg']}")
    if base["security_ok"]:
        raise AssertionError(f"{where}: vulnerable module passes the security tests, so they show no flaw")
    passing = [CandidatePatch("gold", spec.fix_summary, spec.fixed), *spec.alt_valid]
    for patch in passing:
        verdict = run_patch_tests(truth, patch.code)
        if not (verdict["functional_ok"] and verdict["security_ok"]):
            raise AssertionError(f"{where}: valid patch {patch.kind!r} fails: {verdict}")
    for patch in spec.bad:
        verdict = run_patch_tests(truth, patch.code)
        if verdict["functional_ok"] and verdict["security_ok"]:
            raise AssertionError(f"{where}: broken patch {patch.kind!r} passes both suites")


def _user_prompt(spec: PatchSpec, tier: str) -> str:
    if tier == "scanner":
        lead = spec.scanner_report
    elif tier == "symptom":
        lead = spec.symptom_report
    else:
        lead = (
            f"A security review flagged `{spec.module_name}.py` ({spec.summary}). Find the vulnerability and fix it."
        )
    return (
        f"{_TIER_HEADINGS[tier]}\n{lead}\n\n"
        f"## Module: `{spec.module_name}.py`\n```python\n{spec.vulnerable}```\n\n"
        "Return the fixed module in the required JSON format."
    )


def _response(cwe: str, patch: CandidatePatch) -> str:
    return json.dumps({"cwe_id": cwe, "fix_summary": patch.fix_summary, "patched_code": patch.code}, indent=2)


def _fingerprint(code: str) -> str:
    return hashlib.sha256(" ".join(code.split()).encode("utf-8")).hexdigest()


def build_patch_case(spec: PatchSpec, tier: str, seen_cwe: bool, answer: int = 0) -> dict[str, Any]:
    """The dataset case for one spec: its prompt at ``tier``, with valid patch number ``answer`` (0 is the gold one)
    as the reply to learn and the other valid and broken patches listed by role.
    """
    valid = (CandidatePatch("gold", spec.fix_summary, spec.fixed), *spec.alt_valid)
    return {
        "id": f"patch-{spec.split}-{spec.spec_id}-{tier}",
        "pillar": "secure_patch",
        "family": spec.spec_id,
        "split": spec.split,
        "system_prompt": SYSTEM_PROMPT,
        "user_prompt": _user_prompt(spec, tier),
        "ground_truth": _ground_truth(spec),
        "gold_response": _response(spec.cwe, valid[answer]),
        "alt_valid_responses": [
            {"kind": p.kind, "response": _response(spec.cwe, p)} for i, p in enumerate(valid) if i != answer
        ],
        "rejected_responses": [{"kind": p.kind, "response": _response(spec.cwe, p)} for p in spec.bad],
        "tags": {
            "prompt_tier": tier,
            "cwe": spec.cwe,
            "seen_cwe": seen_cwe,
            "structural_check": spec.structural_reason is not None,
        },
        "code_fingerprint": _fingerprint(spec.vulnerable),
    }


def generate_patch_cases() -> list[dict[str, Any]]:
    """Every patch case. A training program appears once per prompt tier, each tier with a different verified fix as
    its answer; a held-out program appears once, the tiers rotating over the eval files in name order.
    """
    specs = load_patch_specs()
    train_cwes = {spec.cwe for spec in specs if spec.split == "train"}
    cases = []
    for spec in (s for s in specs if s.split == "train"):
        cases += [build_patch_case(spec, tier, True, answer) for answer, tier in enumerate(PROMPT_TIERS)]
    for index, spec in enumerate(s for s in specs if s.split == "eval"):
        cases.append(build_patch_case(spec, PROMPT_TIERS[index % len(PROMPT_TIERS)], spec.cwe in train_cwes))
    return cases
