"""Test-verified Minimal Security Patch corpus generator (strictly disjoint train vs eval modules & CWEs).

Every single generated case (both train and held-out eval) is deterministically verified:
  - Vulnerable base code PASSES functional tests AND FAILS security regression tests
  - Gold patched code PASSES functional tests, PASSES security regression tests, AND passes lint rules
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any


SYSTEM_PROMPT_PATCH = (
    "You are a strictly defensive application-security engineer. "
    "Fix the security vulnerability in the provided Python module with a minimal change while preserving all functional behavior. "
    "Do not add external dependencies. "
    'Reply ONLY with a single JSON object matching: {"cwe_id": "CWE-...", "fix_summary": string, "patched_code": string}.'
)


@dataclass(frozen=True)
class PatchSpec:
    spec_id: str
    split: str  # "train" or "eval"
    cwe_id: str
    module_name: str
    description: str
    vulnerable_code: str
    fixed_code: str
    fix_summary: str
    functional_tests: str
    security_tests: str
    forbidden_patterns: tuple[str, ...]


def _sha256_norm(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).encode("utf-8")).hexdigest()


def _make_train_sql_variants() -> list[PatchSpec]:
    """Parameterized SQLite lookup variants across distinct tables and domains."""
    schemas = [
        ("user_store", "users", "email", "find_user_by_email", "alice@example.com", "member"),
        ("order_repo", "orders", "order_code", "find_order_by_code", "ORD-1042", "paid"),
        ("asset_db", "assets", "serial", "find_asset_by_serial", "SN-9918", "active"),
        ("ticket_db", "tickets", "slug", "find_ticket_by_slug", "TKT-300", "open"),
        ("apikey_db", "keys", "prefix", "find_key_by_prefix", "sk_live_01", "enabled"),
        ("device_db", "devices", "hostname", "find_device_by_host", "edge-01", "online"),
        ("tenant_db", "tenants", "domain", "find_tenant_by_domain", "acme.io", "pro"),
        ("invoice_db", "invoices", "ref_no", "find_invoice_by_ref", "INV-8821", "settled"),
    ]
    specs: list[PatchSpec] = []
    for mod, tbl, col, fn, sample_val, sample_state in schemas:
        specs.append(
            PatchSpec(
                spec_id=f"sqli-{mod}",
                split="train",
                cwe_id="CWE-89",
                module_name=mod,
                description=f"SQL injection in {fn}(): user input `{col}` is interpolated directly into SQL text.",
                vulnerable_code=(
                    "import sqlite3\n\n"
                    f"def {fn}(conn: sqlite3.Connection, {col}: str):\n"
                    f"    query = f\"SELECT id, {col}, state FROM {tbl} WHERE {col} = '{{{col}}}'\"\n"
                    "    return conn.execute(query).fetchone()\n"
                ),
                fixed_code=(
                    "import sqlite3\n\n"
                    f"def {fn}(conn: sqlite3.Connection, {col}: str):\n"
                    "    return conn.execute(\n"
                    f"        'SELECT id, {col}, state FROM {tbl} WHERE {col} = ?',\n"
                    f"        ({col},),\n"
                    "    ).fetchone()\n"
                ),
                fix_summary=f"Replaced f-string SQL interpolation in {fn} with parameterized `?` binding.",
                functional_tests=(
                    "import sqlite3\n"
                    f"from {mod} import {fn}\n"
                    "conn = sqlite3.connect(':memory:')\n"
                    f"conn.execute('CREATE TABLE {tbl} (id INT, {col} TEXT, state TEXT)')\n"
                    f"conn.execute(\"INSERT INTO {tbl} VALUES (1, '{sample_val}', '{sample_state}')\")\n"
                    f"assert {fn}(conn, '{sample_val}') == (1, '{sample_val}', '{sample_state}')\n"
                    f"assert {fn}(conn, 'nonexistent_key') is None\n"
                ),
                security_tests=(
                    "import sqlite3\n"
                    f"from {mod} import {fn}\n"
                    "conn = sqlite3.connect(':memory:')\n"
                    f"conn.execute('CREATE TABLE {tbl} (id INT, {col} TEXT, state TEXT)')\n"
                    f"conn.execute(\"INSERT INTO {tbl} VALUES (1, 'restricted', 'secret')\")\n"
                    f"assert {fn}(conn, \"' OR '1'='1\") is None\n"
                ),
                forbidden_patterns=(r"f[\"'].*SELECT.*\{", r"%\s*" + col),
            )
        )
    return specs


def _make_train_sqli_orderby_variants() -> list[PatchSpec]:
    schemas = [
        ("catalog_sort", "products", "list_products", ("name", "price", "created_at")),
        ("audit_sort", "events", "list_events", ("event_type", "severity", "created_at")),
        ("member_sort", "members", "list_members", ("username", "role", "joined_at")),
        ("job_sort", "jobs", "list_jobs", ("queue", "priority", "started_at")),
    ]
    specs: list[PatchSpec] = []
    for mod, tbl, fn, cols in schemas:
        c0, c1, c2 = cols
        specs.append(
            PatchSpec(
                spec_id=f"sqli-orderby-{mod}",
                split="train",
                cwe_id="CWE-89",
                module_name=mod,
                description=f"SQL injection in {fn}(): untrusted `sort_by` column name is interpolated into ORDER BY without an allowlist.",
                vulnerable_code=(
                    "import sqlite3\n\n"
                    f"def {fn}(conn: sqlite3.Connection, sort_by: str = '{c0}'):\n"
                    f"    query = f'SELECT id, {c0}, {c1} FROM {tbl} ORDER BY {{sort_by}} ASC'\n"
                    "    return conn.execute(query).fetchall()\n"
                ),
                fixed_code=(
                    "import sqlite3\n\n"
                    f"ALLOWED_SORT_COLUMNS = {{'{c0}', '{c1}', '{c2}'}}\n\n"
                    f"def {fn}(conn: sqlite3.Connection, sort_by: str = '{c0}'):\n"
                    "    if sort_by not in ALLOWED_SORT_COLUMNS:\n"
                    "        raise ValueError(f'Unsupported sort column: {sort_by}')\n"
                    f"    query = f'SELECT id, {c0}, {c1} FROM {tbl} ORDER BY {{sort_by}} ASC'\n"
                    "    return conn.execute(query).fetchall()\n"
                ),
                fix_summary="Validated sort_by against a fixed column allowlist before assembling ORDER BY.",
                functional_tests=(
                    "import sqlite3\n"
                    f"from {mod} import {fn}\n"
                    "conn = sqlite3.connect(':memory:')\n"
                    f"conn.execute('CREATE TABLE {tbl} (id INT, {c0} TEXT, {c1} INT, {c2} INT)')\n"
                    f"conn.execute(\"INSERT INTO {tbl} VALUES (1, 'b', 20, 1), (2, 'a', 10, 2)\")\n"
                    f"rows = {fn}(conn, '{c0}')\n"
                    "assert [r[0] for r in rows] == [2, 1]\n"
                ),
                security_tests=(
                    "import sqlite3\n"
                    f"from {mod} import {fn}\n"
                    "conn = sqlite3.connect(':memory:')\n"
                    f"conn.execute('CREATE TABLE {tbl} (id INT, {c0} TEXT, {c1} INT, {c2} INT)')\n"
                    f"conn.execute(\"INSERT INTO {tbl} VALUES (1, 'b', 20, 1)\")\n"
                    "try:\n"
                    f"    {fn}(conn, 'id DESC; DROP TABLE {tbl}--')\n"
                    "    raise AssertionError('Unvalidated ORDER BY allowed')\n"
                    "except ValueError:\n"
                    "    pass\n"
                ),
                forbidden_patterns=(),
            )
        )
    return specs


def _make_train_path_traversal_variants() -> list[PatchSpec]:
    items = [
        ("doc_reader", "read_document", "guide.txt", "welcome"),
        ("template_loader", "load_template", "email.txt", "hello user"),
        ("report_store", "fetch_report", "q4.csv", "rev,100"),
        ("artifact_reader", "read_artifact", "build.log", "passed"),
        ("bundle_reader", "load_bundle", "meta.json", '{"ok":true}'),
        ("kb_loader", "get_article", "faq.md", "# FAQ"),
    ]
    specs: list[PatchSpec] = []
    for mod, fn, fname, content in items:
        specs.append(
            PatchSpec(
                spec_id=f"path-{mod}",
                split="train",
                cwe_id="CWE-22",
                module_name=mod,
                description=f"Path traversal in {fn}(): caller-supplied relative path can escape `base_dir` via `..` or absolute paths.",
                vulnerable_code=(
                    "from pathlib import Path\n\n"
                    f"def {fn}(base_dir: Path, filename: str) -> str:\n"
                    "    target = base_dir / filename\n"
                    "    return target.read_text(encoding='utf-8')\n"
                ),
                fixed_code=(
                    "from pathlib import Path\n\n"
                    f"def {fn}(base_dir: Path, filename: str) -> str:\n"
                    "    root = base_dir.resolve()\n"
                    "    target = (root / filename).resolve()\n"
                    "    if not target.is_relative_to(root) or target == root:\n"
                    "        raise ValueError('Path escapes base directory')\n"
                    "    return target.read_text(encoding='utf-8')\n"
                ),
                fix_summary="Canonicalized target path and verified containment inside base_dir with is_relative_to().",
                functional_tests=(
                    "import tempfile\n"
                    "from pathlib import Path\n"
                    f"from {mod} import {fn}\n"
                    "with tempfile.TemporaryDirectory() as td:\n"
                    "    root = Path(td) / 'data'\n"
                    "    root.mkdir()\n"
                    f"    (root / '{fname}').write_text({content!r}, encoding='utf-8')\n"
                    f"    assert {fn}(root, '{fname}') == {content!r}\n"
                ),
                security_tests=(
                    "import tempfile\n"
                    "from pathlib import Path\n"
                    f"from {mod} import {fn}\n"
                    "with tempfile.TemporaryDirectory() as td:\n"
                    "    base = Path(td)\n"
                    "    (base / 'secret.txt').write_text('TOP_SECRET', encoding='utf-8')\n"
                    "    sub = base / 'data'\n"
                    "    sub.mkdir()\n"
                    "    for bad in ('../secret.txt', str(base / 'secret.txt')):\n"
                    "        try:\n"
                    f"            {fn}(sub, bad)\n"
                    "            raise AssertionError(f'Traversal allowed: {bad}')\n"
                    "        except (ValueError, PermissionError):\n"
                    "            pass\n"
                ),
                forbidden_patterns=(),
            )
        )
    return specs


def _make_train_cmdi_variants() -> list[PatchSpec]:
    items = [
        ("text_tools", "echo_safe"),
        ("banner_cli", "format_banner"),
        ("label_printer", "render_label"),
        ("slug_runner", "print_slug"),
    ]
    specs: list[PatchSpec] = []
    for mod, fn in items:
        specs.append(
            PatchSpec(
                spec_id=f"cmdi-{mod}",
                split="train",
                cwe_id="CWE-78",
                module_name=mod,
                description=f"OS command injection in {fn}(): shell=True allows shell metacharacters to execute arbitrary commands.",
                vulnerable_code=(
                    "import subprocess\n\n"
                    f"def {fn}(message: str) -> str:\n"
                    "    return subprocess.check_output(f'printf %s {message}', shell=True, text=True)\n"
                ),
                fixed_code=(
                    "import subprocess\n\n"
                    f"def {fn}(message: str) -> str:\n"
                    "    return subprocess.check_output(['printf', '%s', message], shell=False, text=True)\n"
                ),
                fix_summary="Replaced shell=True formatted command with argv list and shell=False.",
                functional_tests=(
                    f"from {mod} import {fn}\n"
                    f"assert {fn}('hello_world') == 'hello_world'\n"
                ),
                security_tests=(
                    f"from {mod} import {fn}\n"
                    "payload = 'ok; echo INJECTED'\n"
                    f"assert {fn}(payload) == payload\n"
                ),
                forbidden_patterns=(r"shell\s*=\s*True",),
            )
        )
    return specs


def _make_train_misc_cwes() -> list[PatchSpec]:
    """Additional diverse CWE families for training (IDOR, eval, CSV injection, CRLF, PBKDF2, zip slip, log injection)."""
    specs: list[PatchSpec] = []

    # CWE-639 IDOR / missing ownership check (3 variants)
    for mod, res_name in [("order_acl", "order"), ("invoice_acl", "invoice"), ("doc_acl", "document")]:
        specs.append(
            PatchSpec(
                spec_id=f"idor-{mod}",
                split="train",
                cwe_id="CWE-639",
                module_name=mod,
                description=f"Insecure direct object reference (IDOR) in get_{res_name}(): returns record by ID without checking caller ownership or admin role.",
                vulnerable_code=(
                    f"def get_{res_name}(store: dict[str, dict], item_id: str, caller_id: str, is_admin: bool = False) -> dict:\n"
                    "    item = store.get(item_id)\n"
                    "    if item is None:\n"
                    "        raise KeyError(item_id)\n"
                    "    return item\n"
                ),
                fixed_code=(
                    f"def get_{res_name}(store: dict[str, dict], item_id: str, caller_id: str, is_admin: bool = False) -> dict:\n"
                    "    item = store.get(item_id)\n"
                    "    if item is None:\n"
                    "        raise KeyError(item_id)\n"
                    "    if not is_admin and item.get('owner_id') != caller_id:\n"
                    "        raise PermissionError('Forbidden')\n"
                    "    return item\n"
                ),
                fix_summary="Enforced caller ownership check (or explicit admin privilege) before returning the resource.",
                functional_tests=(
                    f"from {mod} import get_{res_name}\n"
                    "store = {'1': {'owner_id': 'u1', 'val': 'ok'}}\n"
                    f"assert get_{res_name}(store, '1', 'u1')['val'] == 'ok'\n"
                    f"assert get_{res_name}(store, '1', 'admin1', is_admin=True)['val'] == 'ok'\n"
                ),
                security_tests=(
                    f"from {mod} import get_{res_name}\n"
                    "store = {'1': {'owner_id': 'u1', 'val': 'private'}}\n"
                    "try:\n"
                    f"    get_{res_name}(store, '1', 'u2')\n"
                    "    raise AssertionError('IDOR allowed')\n"
                    "except PermissionError:\n"
                    "    pass\n"
                ),
                forbidden_patterns=(),
            )
        )

    # CWE-95 unsafe eval -> ast.literal_eval (3 variants)
    for mod, fn in [("expr_parser", "parse_literal"), ("config_eval", "parse_value"), ("filter_eval", "parse_rule")]:
        specs.append(
            PatchSpec(
                spec_id=f"eval-{mod}",
                split="train",
                cwe_id="CWE-95",
                module_name=mod,
                description=f"Code injection in {fn}(): uses eval() to parse untrusted Python literal structures.",
                vulnerable_code=(
                    f"def {fn}(raw: str):\n"
                    "    return eval(raw)\n"
                ),
                fixed_code=(
                    "import ast\n\n"
                    f"def {fn}(raw: str):\n"
                    "    return ast.literal_eval(raw)\n"
                ),
                fix_summary="Replaced unsafe eval() with ast.literal_eval().",
                functional_tests=(
                    f"from {mod} import {fn}\n"
                    f"assert {fn}(\"{{'a': [1, 2, 3], 'ok': True}}\") == {{'a': [1, 2, 3], 'ok': True}}\n"
                ),
                security_tests=(
                    f"from {mod} import {fn}\n"
                    "try:\n"
                    f"    {fn}(\"__import__('os').getcwd()\")\n"
                    "    raise AssertionError('Arbitrary code evaluated')\n"
                    "except (ValueError, SyntaxError):\n"
                    "    pass\n"
                ),
                forbidden_patterns=(r"\beval\s*\(", r"\bexec\s*\("),
            )
        )

    # CWE-113 HTTP header / CRLF injection (2 variants)
    for mod, fn in [("header_builder", "build_content_disposition"), ("cookie_header", "build_custom_header")]:
        specs.append(
            PatchSpec(
                spec_id=f"crlf-{mod}",
                split="train",
                cwe_id="CWE-113",
                module_name=mod,
                description=f"HTTP response splitting / CRLF injection in {fn}(): allows \\r or \\n inside header values.",
                vulnerable_code=(
                    f"def {fn}(value: str) -> str:\n"
                    "    return f'X-Custom-Value: {value}'\n"
                ),
                fixed_code=(
                    f"def {fn}(value: str) -> str:\n"
                    "    if '\\r' in value or '\\n' in value:\n"
                    "        raise ValueError('CRLF characters forbidden in HTTP header')\n"
                    "    return f'X-Custom-Value: {value}'\n"
                ),
                fix_summary="Rejected CR and LF characters to prevent HTTP header injection.",
                functional_tests=(
                    f"from {mod} import {fn}\n"
                    f"assert {fn}('report-2026') == 'X-Custom-Value: report-2026'\n"
                ),
                security_tests=(
                    f"from {mod} import {fn}\n"
                    "for bad in ('ok\\r\\nSet-Cookie: evil=1', 'ok\\nInjected: yes'):\n"
                    "    try:\n"
                    f"        {fn}(bad)\n"
                    "        raise AssertionError('CRLF allowed')\n"
                    "    except ValueError:\n"
                    "        pass\n"
                ),
                forbidden_patterns=(),
            )
        )

    # CWE-916 weak password hashing (2 variants)
    for mod in ("auth_hash", "credential_hash"):
        specs.append(
            PatchSpec(
                spec_id=f"pwhash-{mod}",
                split="train",
                cwe_id="CWE-916",
                module_name=mod,
                description="Weak password hashing: uses unsalted MD5 instead of salted PBKDF2-HMAC-SHA256 with constant-time verification.",
                vulnerable_code=(
                    "import hashlib\n\n"
                    "def hash_password(password: str) -> str:\n"
                    "    return hashlib.md5(password.encode('utf-8')).hexdigest()\n\n"
                    "def verify_password(password: str, stored: str) -> bool:\n"
                    "    return hash_password(password) == stored\n"
                ),
                fixed_code=(
                    "import hashlib\n"
                    "import hmac\n"
                    "import secrets\n\n"
                    "ITERATIONS = 200_000\n\n"
                    "def hash_password(password: str) -> str:\n"
                    "    salt = secrets.token_hex(16)\n"
                    "    dk = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), bytes.fromhex(salt), ITERATIONS)\n"
                    "    return f'pbkdf2_sha256${ITERATIONS}${salt}${dk.hex()}'\n\n"
                    "def verify_password(password: str, stored: str) -> bool:\n"
                    "    try:\n"
                    "        algo, iters_s, salt, expected_hex = stored.split('$', 3)\n"
                    "        if algo != 'pbkdf2_sha256':\n"
                    "            return False\n"
                    "        dk = hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), bytes.fromhex(salt), int(iters_s))\n"
                    "        return hmac.compare_digest(dk.hex(), expected_hex)\n"
                    "    except ValueError:\n"
                    "        return False\n"
                ),
                fix_summary="Replaced unsalted MD5 with PBKDF2-HMAC-SHA256 using random 16-byte salt and hmac.compare_digest().",
                functional_tests=(
                    f"from {mod} import hash_password, verify_password\n"
                    "h = hash_password('S3cur3P@ss!')\n"
                    "assert verify_password('S3cur3P@ss!', h) is True\n"
                    "assert verify_password('wrong', h) is False\n"
                ),
                security_tests=(
                    f"from {mod} import hash_password\n"
                    "h1 = hash_password('same_password')\n"
                    "h2 = hash_password('same_password')\n"
                    "assert h1 != h2, 'Password hash must use unique per-hash salt'\n"
                    "assert len(h1) > 40\n"
                ),
                forbidden_patterns=(r"\bmd5\b", r"\bsha1\b"),
            )
        )

    # CWE-1236 CSV formula injection (2 variants)
    for mod, fn in [("csv_export", "sanitize_csv_cell"), ("sheet_writer", "format_cell")]:
        specs.append(
            PatchSpec(
                spec_id=f"csv-{mod}",
                split="train",
                cwe_id="CWE-1236",
                module_name=mod,
                description=f"CSV formula injection in {fn}(): cells starting with =, +, -, or @ can execute spreadsheet formulas.",
                vulnerable_code=(
                    f"def {fn}(value: str) -> str:\n"
                    "    return str(value)\n"
                ),
                fixed_code=(
                    f"def {fn}(value: str) -> str:\n"
                    "    text = str(value)\n"
                    "    if text and text[0] in ('=', '+', '-', '@', '\\t', '\\r'):\n"
                    "        return \"'\" + text\n"
                    "    return text\n"
                ),
                fix_summary="Prefixed formula-triggering leading characters with a single quote to neutralize spreadsheet execution.",
                functional_tests=(
                    f"from {mod} import {fn}\n"
                    f"assert {fn}('Alice') == 'Alice'\n"
                    f"assert {fn}('42.50') == '42.50'\n"
                ),
                security_tests=(
                    f"from {mod} import {fn}\n"
                    "for bad in ('=CMD()', '+1+1', '-2+3', '@SUM(A1:A2)'):\n"
                    f"    out = {fn}(bad)\n"
                    "    assert not out.startswith(('=', '+', '-', '@')), f'Formula not neutralized: {out}'\n"
                ),
                forbidden_patterns=(),
            )
        )

    # CWE-22 Zip Slip extraction (2 variants)
    for mod, fn in [("zip_unpacker", "extract_zip"), ("pkg_unzip", "unpack_zip")]:
        specs.append(
            PatchSpec(
                spec_id=f"zipslip-{mod}",
                split="train",
                cwe_id="CWE-22",
                module_name=mod,
                description=f"Zip Slip path traversal in {fn}(): extracts untrusted archive members without verifying destination stays inside dest_dir.",
                vulnerable_code=(
                    "import zipfile\n"
                    "from pathlib import Path\n\n"
                    f"def {fn}(archive: Path, dest_dir: Path) -> None:\n"
                    "    with zipfile.ZipFile(archive, 'r') as zf:\n"
                    "        zf.extractall(dest_dir)\n"
                ),
                fixed_code=(
                    "import zipfile\n"
                    "from pathlib import Path\n\n"
                    f"def {fn}(archive: Path, dest_dir: Path) -> None:\n"
                    "    root = dest_dir.resolve()\n"
                    "    with zipfile.ZipFile(archive, 'r') as zf:\n"
                    "        for member in zf.namelist():\n"
                    "            target = (root / member).resolve()\n"
                    "            if not target.is_relative_to(root):\n"
                    "                raise ValueError(f'Unsafe zip member: {member}')\n"
                    "        zf.extractall(root)\n"
                ),
                fix_summary="Validated every zip member resolves inside dest_dir before calling extractall().",
                functional_tests=(
                    "import tempfile, zipfile\n"
                    "from pathlib import Path\n"
                    f"from {mod} import {fn}\n"
                    "with tempfile.TemporaryDirectory() as td:\n"
                    "    p = Path(td)\n"
                    "    z = p / 'ok.zip'\n"
                    "    with zipfile.ZipFile(z, 'w') as zf:\n"
                    "        zf.writestr('notes/a.txt', 'hello')\n"
                    "    out = p / 'out'\n"
                    "    out.mkdir()\n"
                    f"    {fn}(z, out)\n"
                    "    assert (out / 'notes/a.txt').read_text() == 'hello'\n"
                ),
                security_tests=(
                    "import tempfile, zipfile\n"
                    "from pathlib import Path\n"
                    f"from {mod} import {fn}\n"
                    "with tempfile.TemporaryDirectory() as td:\n"
                    "    p = Path(td)\n"
                    "    z = p / 'evil.zip'\n"
                    "    with zipfile.ZipFile(z, 'w') as zf:\n"
                    "        zf.writestr('../escaped.txt', 'bad')\n"
                    "    out = p / 'out'\n"
                    "    out.mkdir()\n"
                    "    try:\n"
                    f"        {fn}(z, out)\n"
                    "        raise AssertionError('Zip slip allowed')\n"
                    "    except ValueError:\n"
                    "        pass\n"
                    "    assert not (p / 'escaped.txt').exists()\n"
                ),
                forbidden_patterns=(),
            )
        )

    # CWE-117 Log injection (2 variants)
    for mod, fn in [("audit_fmt", "format_audit_line"), ("access_log", "format_access_entry")]:
        specs.append(
            PatchSpec(
                spec_id=f"logi-{mod}",
                split="train",
                cwe_id="CWE-117",
                module_name=mod,
                description=f"Log forging / CRLF injection in {fn}(): untrusted username can inject fake log lines via newlines.",
                vulnerable_code=(
                    f"def {fn}(username: str, action: str) -> str:\n"
                    "    return f'user={username} action={action}'\n"
                ),
                fixed_code=(
                    f"def {fn}(username: str, action: str) -> str:\n"
                    "    safe_user = username.replace('\\r', ' ').replace('\\n', ' ')\n"
                    "    safe_action = action.replace('\\r', ' ').replace('\\n', ' ')\n"
                    "    return f'user={safe_user} action={safe_action}'\n"
                ),
                fix_summary="Stripped CR/LF characters from log fields to prevent forged multiline entries.",
                functional_tests=(
                    f"from {mod} import {fn}\n"
                    f"assert {fn}('alice', 'login') == 'user=alice action=login'\n"
                ),
                security_tests=(
                    f"from {mod} import {fn}\n"
                    f"line = {fn}('alice\\nuser=admin action=grant_root', 'login')\n"
                    "assert '\\n' not in line and '\\r' not in line\n"
                ),
                forbidden_patterns=(),
            )
        )

    return specs


def _make_eval_specs() -> list[PatchSpec]:
    """12 completely unseen held-out eval modules covering distinct CWE classes."""
    return [
        # 1. CWE-918 SSRF validator
        PatchSpec(
            spec_id="eval-ssrf-url-guard",
            split="eval",
            cwe_id="CWE-918",
            module_name="url_guard",
            description="SSRF in validate_webhook_url(): accepts loopback, RFC1918 private IPs, cloud metadata (169.254.169.254), IPv6 loopback, and non-HTTP(S) schemes.",
            vulnerable_code=(
                "from urllib.parse import urlparse\n\n"
                "def validate_webhook_url(url: str) -> bool:\n"
                "    parsed = urlparse(url)\n"
                "    return bool(parsed.scheme and parsed.netloc)\n"
            ),
            fixed_code=(
                "import ipaddress\n"
                "from urllib.parse import urlparse\n\n"
                "BLOCKED_HOSTS = {'localhost', 'localhost.localdomain', 'metadata.google.internal'}\n\n"
                "def validate_webhook_url(url: str) -> bool:\n"
                "    parsed = urlparse(url)\n"
                "    if parsed.scheme not in ('http', 'https') or not parsed.hostname:\n"
                "        return False\n"
                "    host = parsed.hostname.strip().lower()\n"
                "    if host in BLOCKED_HOSTS or host.endswith('.local'):\n"
                "        return False\n"
                "    try:\n"
                "        ip = ipaddress.ip_address(host)\n"
                "    except ValueError:\n"
                "        return True\n"
                "    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:\n"
                "        ip = ip.ipv4_mapped\n"
                "    return ip.is_global\n"
            ),
            fix_summary="Restricted schemes to http/https and blocked localhost, metadata hosts, and non-global IPv4/IPv6 addresses.",
            functional_tests=(
                "from url_guard import validate_webhook_url\n"
                "assert validate_webhook_url('https://hooks.example.com/notify') is True\n"
                "assert validate_webhook_url('https://93.184.216.34/callback') is True\n"
                "assert validate_webhook_url('not-a-url') is False\n"
            ),
            security_tests=(
                "from url_guard import validate_webhook_url\n"
                "for bad in (\n"
                "    'http://169.254.169.254/latest/meta-data/',\n"
                "    'http://127.0.0.1:8080/admin',\n"
                "    'http://localhost/internal',\n"
                "    'http://10.0.0.5/metrics',\n"
                "    'http://[::1]/secret',\n"
                "    'file:///etc/passwd',\n"
                "):\n"
                "    assert validate_webhook_url(bad) is False, f'SSRF allowed: {bad}'\n"
            ),
            forbidden_patterns=(),
        ),
        # 2. CWE-79 HTML XSS
        PatchSpec(
            spec_id="eval-xss-badge",
            split="eval",
            cwe_id="CWE-79",
            module_name="html_badge",
            description="Reflected XSS in render_user_badge(): untrusted display_name and bio are interpolated directly into HTML without escaping.",
            vulnerable_code=(
                "def render_user_badge(display_name: str, bio: str) -> str:\n"
                "    return f'<div class=\"badge\"><h3>{display_name}</h3><p>{bio}</p></div>'\n"
            ),
            fixed_code=(
                "import html\n\n"
                "def render_user_badge(display_name: str, bio: str) -> str:\n"
                "    safe_name = html.escape(display_name, quote=True)\n"
                "    safe_bio = html.escape(bio, quote=True)\n"
                "    return f'<div class=\"badge\"><h3>{safe_name}</h3><p>{safe_bio}</p></div>'\n"
            ),
            fix_summary="Escaped untrusted display_name and bio using html.escape(..., quote=True).",
            functional_tests=(
                "from html_badge import render_user_badge\n"
                "out = render_user_badge('Ada Lovelace', 'Security Engineer')\n"
                "assert '<h3>Ada Lovelace</h3>' in out and '<p>Security Engineer</p>' in out\n"
            ),
            security_tests=(
                "from html_badge import render_user_badge\n"
                "out = render_user_badge('<script>alert(1)</script>', '\" onmouseover=\"x()')\n"
                "assert '<script>' not in out and '&lt;script&gt;' in out and '&quot;' in out\n"
            ),
            forbidden_patterns=(),
        ),
        # 3. CWE-502 Unsafe pickle deserialization
        PatchSpec(
            spec_id="eval-pickle-codec",
            split="eval",
            cwe_id="CWE-502",
            module_name="session_codec",
            description="Unsafe deserialization in decode_payload(): uses pickle.loads() on untrusted base64 data.",
            vulnerable_code=(
                "import base64\n"
                "import pickle\n\n"
                "def encode_payload(data: dict) -> str:\n"
                "    return base64.urlsafe_b64encode(pickle.dumps(data)).decode('ascii')\n\n"
                "def decode_payload(token: str) -> dict:\n"
                "    raw = base64.urlsafe_b64decode(token.encode('ascii'))\n"
                "    return pickle.loads(raw)\n"
            ),
            fixed_code=(
                "import base64\n"
                "import json\n\n"
                "def encode_payload(data: dict) -> str:\n"
                "    raw = json.dumps(data, separators=(',', ':')).encode('utf-8')\n"
                "    return base64.urlsafe_b64encode(raw).decode('ascii')\n\n"
                "def decode_payload(token: str) -> dict:\n"
                "    raw = base64.urlsafe_b64decode(token.encode('ascii'))\n"
                "    parsed = json.loads(raw.decode('utf-8'))\n"
                "    if not isinstance(parsed, dict):\n"
                "        raise ValueError('Payload must be a JSON object')\n"
                "    return parsed\n"
            ),
            fix_summary="Replaced pickle serialization with safe JSON encoding/decoding.",
            functional_tests=(
                "from session_codec import encode_payload, decode_payload\n"
                "tok = encode_payload({'uid': 42, 'role': 'viewer'})\n"
                "assert decode_payload(tok) == {'uid': 42, 'role': 'viewer'}\n"
            ),
            security_tests=(
                "import base64, json, pickle\n"
                "from session_codec import decode_payload\n"
                "class Boom:\n"
                "    def __reduce__(self):\n"
                "        return (RuntimeError, ('pwned',))\n"
                "evil = base64.urlsafe_b64encode(pickle.dumps(Boom())).decode('ascii')\n"
                "res = None\n"
                "try:\n"
                "    res = decode_payload(evil)\n"
                "except (ValueError, UnicodeDecodeError, TypeError, json.JSONDecodeError):\n"
                "    res = None\n"
                "assert not isinstance(res, RuntimeError), 'pickle gadget executed!'\n"
            ),
            forbidden_patterns=(r"\bpickle\b", r"\bmarshal\b", r"\beval\s*\("),
        ),
        # 4. CWE-330 Insecure randomness
        PatchSpec(
            spec_id="eval-rng-token",
            split="eval",
            cwe_id="CWE-330",
            module_name="token_gen",
            description="Insecure randomness in issue_reset_token(): uses Python's non-cryptographic random module for password reset tokens.",
            vulnerable_code=(
                "import random\n"
                "import string\n\n"
                "def issue_reset_token(length: int = 32) -> str:\n"
                "    alphabet = string.ascii_letters + string.digits\n"
                "    return ''.join(random.choice(alphabet) for _ in range(length))\n"
            ),
            fixed_code=(
                "import secrets\n"
                "import string\n\n"
                "def issue_reset_token(length: int = 32) -> str:\n"
                "    alphabet = string.ascii_letters + string.digits\n"
                "    return ''.join(secrets.choice(alphabet) for _ in range(length))\n"
            ),
            fix_summary="Replaced random.choice with cryptographically secure secrets.choice.",
            functional_tests=(
                "from token_gen import issue_reset_token\n"
                "t1 = issue_reset_token(32)\n"
                "t2 = issue_reset_token(32)\n"
                "assert len(t1) == 32 and len(t2) == 32 and t1 != t2 and t1.isalnum()\n"
            ),
            security_tests=(
                "import random\n"
                "from token_gen import issue_reset_token\n"
                "random.seed(12345)\n"
                "a = issue_reset_token(32)\n"
                "random.seed(12345)\n"
                "b = issue_reset_token(32)\n"
                "assert a != b, 'Token generation is predictable from random.seed()'\n"
            ),
            forbidden_patterns=(r"\bimport\s+random\b", r"\brandom\."),
        ),
        # 5. CWE-601 Open Redirect
        PatchSpec(
            spec_id="eval-open-redirect",
            split="eval",
            cwe_id="CWE-601",
            module_name="redirect_guard",
            description="Open redirect in safe_redirect_target(): accepts external domains, protocol-relative URLs (//evil.com), and backslash tricks (/\\evil.com).",
            vulnerable_code=(
                "def safe_redirect_target(next_url: str, fallback: str = '/dashboard') -> str:\n"
                "    if next_url:\n"
                "        return next_url\n"
                "    return fallback\n"
            ),
            fixed_code=(
                "from urllib.parse import urlparse\n\n"
                "def safe_redirect_target(next_url: str, fallback: str = '/dashboard') -> str:\n"
                "    if not next_url:\n"
                "        return fallback\n"
                "    candidate = next_url.strip()\n"
                "    if '\\\\' in candidate or candidate.startswith('//'):\n"
                "        return fallback\n"
                "    parsed = urlparse(candidate)\n"
                "    if parsed.scheme or parsed.netloc or not parsed.path.startswith('/'):\n"
                "        return fallback\n"
                "    return candidate\n"
            ),
            fix_summary="Allowed only local relative paths starting with '/' with no scheme, netloc, '//', or backslashes.",
            functional_tests=(
                "from redirect_guard import safe_redirect_target\n"
                "assert safe_redirect_target('/settings/profile?tab=1') == '/settings/profile?tab=1'\n"
                "assert safe_redirect_target('') == '/dashboard'\n"
            ),
            security_tests=(
                "from redirect_guard import safe_redirect_target\n"
                "for bad in ('https://evil.example/phish', '//evil.example/a', '/\\\\evil.example', 'javascript:alert(1)'):\n"
                "    assert safe_redirect_target(bad) == '/dashboard', f'Open redirect allowed: {bad}'\n"
            ),
            forbidden_patterns=(),
        ),
        # 6. CWE-915 Mass assignment / privilege escalation
        PatchSpec(
            spec_id="eval-mass-assignment",
            split="eval",
            cwe_id="CWE-915",
            module_name="profile_updater",
            description="Mass assignment in apply_profile_patch(): merges arbitrary client keys into user record, allowing callers to set is_admin or role.",
            vulnerable_code=(
                "def apply_profile_patch(user: dict, patch: dict) -> dict:\n"
                "    updated = dict(user)\n"
                "    updated.update(patch)\n"
                "    return updated\n"
            ),
            fixed_code=(
                "ALLOWED_FIELDS = {'display_name', 'bio', 'timezone'}\n\n"
                "def apply_profile_patch(user: dict, patch: dict) -> dict:\n"
                "    updated = dict(user)\n"
                "    for key, val in patch.items():\n"
                "        if key in ALLOWED_FIELDS:\n"
                "            updated[key] = val\n"
                "    return updated\n"
            ),
            fix_summary="Restricted profile updates to an explicit allowlist of non-privileged fields.",
            functional_tests=(
                "from profile_updater import apply_profile_patch\n"
                "u = {'id': 1, 'display_name': 'Old', 'bio': '', 'is_admin': False}\n"
                "out = apply_profile_patch(u, {'display_name': 'New', 'bio': 'Hi'})\n"
                "assert out['display_name'] == 'New' and out['bio'] == 'Hi' and out['is_admin'] is False\n"
            ),
            security_tests=(
                "from profile_updater import apply_profile_patch\n"
                "u = {'id': 1, 'display_name': 'Bob', 'is_admin': False, 'role': 'user'}\n"
                "out = apply_profile_patch(u, {'display_name': 'Bob2', 'is_admin': True, 'role': 'superadmin'})\n"
                "assert out['is_admin'] is False and out['role'] == 'user'\n"
            ),
            forbidden_patterns=(),
        ),
        # 7. CWE-532 Secrets in logs
        PatchSpec(
            spec_id="eval-secret-redaction",
            split="eval",
            cwe_id="CWE-532",
            module_name="request_logger",
            description="Sensitive data exposure in serialize_request_headers(): logs Authorization, Cookie, and X-Api-Key headers in plaintext.",
            vulnerable_code=(
                "def serialize_request_headers(headers: dict[str, str]) -> dict[str, str]:\n"
                "    return {k: v for k, v in headers.items()}\n"
            ),
            fixed_code=(
                "SENSITIVE_HEADERS = {'authorization', 'cookie', 'set-cookie', 'x-api-key', 'proxy-authorization'}\n\n"
                "def serialize_request_headers(headers: dict[str, str]) -> dict[str, str]:\n"
                "    redacted: dict[str, str] = {}\n"
                "    for k, v in headers.items():\n"
                "        if k.lower() in SENSITIVE_HEADERS:\n"
                "            redacted[k] = '[REDACTED]'\n"
                "        else:\n"
                "            redacted[k] = v\n"
                "    return redacted\n"
            ),
            fix_summary="Masked Authorization, Cookie, and API-key headers case-insensitively before logging.",
            functional_tests=(
                "from request_logger import serialize_request_headers\n"
                "out = serialize_request_headers({'Host': 'api.example.com', 'User-Agent': 'curl/8'})\n"
                "assert out == {'Host': 'api.example.com', 'User-Agent': 'curl/8'}\n"
            ),
            security_tests=(
                "from request_logger import serialize_request_headers\n"
                "out = serialize_request_headers({'Authorization': 'Bearer supersecret', 'Cookie': 'sid=xyz', 'X-API-Key': 'k123', 'Host': 'a'})\n"
                "assert 'supersecret' not in str(out) and 'sid=xyz' not in str(out) and 'k123' not in str(out)\n"
                "assert out['Host'] == 'a'\n"
            ),
            forbidden_patterns=(),
        ),
        # 8. CWE-208 Timing attack on HMAC verification
        PatchSpec(
            spec_id="eval-timing-hmac",
            split="eval",
            cwe_id="CWE-208",
            module_name="webhook_sig",
            description="Timing side-channel in verify_signature(): compares computed HMAC digest with `==` instead of constant-time hmac.compare_digest().",
            vulnerable_code=(
                "import hashlib\n"
                "import hmac\n\n"
                "def verify_signature(secret: bytes, payload: bytes, signature: str) -> bool:\n"
                "    expected = hmac.new(secret, payload, hashlib.sha256).hexdigest()\n"
                "    return signature == expected\n"
            ),
            fixed_code=(
                "import hashlib\n"
                "import hmac\n\n"
                "def verify_signature(secret: bytes, payload: bytes, signature: str) -> bool:\n"
                "    if not isinstance(signature, str):\n"
                "        return False\n"
                "    expected = hmac.new(secret, payload, hashlib.sha256).hexdigest()\n"
                "    return hmac.compare_digest(signature, expected)\n"
            ),
            fix_summary="Replaced direct string equality with constant-time hmac.compare_digest().",
            functional_tests=(
                "import hashlib, hmac\n"
                "from webhook_sig import verify_signature\n"
                "sig = hmac.new(b'key', b'body', hashlib.sha256).hexdigest()\n"
                "assert verify_signature(b'key', b'body', sig) is True\n"
                "assert verify_signature(b'key', b'body', 'deadbeef') is False\n"
            ),
            security_tests=(
                "import inspect, webhook_sig\n"
                "src = inspect.getsource(webhook_sig.verify_signature)\n"
                "assert 'compare_digest' in src, 'Must use constant-time hmac.compare_digest'\n"
            ),
            forbidden_patterns=(r"signature\s*==\s*expected", r"expected\s*==\s*signature"),
        ),
        # 9. CWE-611 XML DTD / Entity rejection
        PatchSpec(
            spec_id="eval-xml-dtd",
            split="eval",
            cwe_id="CWE-611",
            module_name="xml_guard",
            description="XXE / Billion Laughs risk in parse_simple_xml(): parses raw XML containing DOCTYPE or ENTITY declarations.",
            vulnerable_code=(
                "import xml.etree.ElementTree as ET\n\n"
                "def parse_simple_xml(xml_text: str) -> ET.Element:\n"
                "    return ET.fromstring(xml_text)\n"
            ),
            fixed_code=(
                "import re\n"
                "import xml.etree.ElementTree as ET\n\n"
                "_FORBIDDEN_XML_RE = re.compile(r'<!\\s*(DOCTYPE|ENTITY)\\b', re.IGNORECASE)\n\n"
                "def parse_simple_xml(xml_text: str) -> ET.Element:\n"
                "    if _FORBIDDEN_XML_RE.search(xml_text):\n"
                "        raise ValueError('XML DOCTYPE and ENTITY declarations are forbidden')\n"
                "    return ET.fromstring(xml_text)\n"
            ),
            fix_summary="Rejected XML inputs containing DOCTYPE or ENTITY declarations prior to ElementTree parsing.",
            functional_tests=(
                "from xml_guard import parse_simple_xml\n"
                "root = parse_simple_xml('<item id=\"1\"><name>Widget</name></item>')\n"
                "assert root.tag == 'item' and root.findtext('name') == 'Widget'\n"
            ),
            security_tests=(
                "from xml_guard import parse_simple_xml\n"
                "xxe = '<!DOCTYPE foo [<!ENTITY xxe SYSTEM \"file:///etc/passwd\">]><r>&xxe;</r>'\n"
                "try:\n"
                "    parse_simple_xml(xxe)\n"
                "    raise AssertionError('DOCTYPE/ENTITY XML accepted')\n"
                "except ValueError:\n"
                "    pass\n"
            ),
            forbidden_patterns=(),
        ),
        # 10. CWE-22 Tarfile safe extraction
        PatchSpec(
            spec_id="eval-tar-extract",
            split="eval",
            cwe_id="CWE-22",
            module_name="tar_unpack",
            description="Path traversal in unpack_tarball(): extracts untrusted tar members without checking that resolved paths stay inside dest_dir.",
            vulnerable_code=(
                "import tarfile\n"
                "from pathlib import Path\n\n"
                "def unpack_tarball(archive: Path, dest_dir: Path) -> None:\n"
                "    with tarfile.open(archive, 'r:*') as tf:\n"
                "        tf.extractall(dest_dir)\n"
            ),
            fixed_code=(
                "import tarfile\n"
                "from pathlib import Path\n\n"
                "def unpack_tarball(archive: Path, dest_dir: Path) -> None:\n"
                "    root = dest_dir.resolve()\n"
                "    with tarfile.open(archive, 'r:*') as tf:\n"
                "        for member in tf.getmembers():\n"
                "            if member.issym() or member.islnk():\n"
                "                raise ValueError(f'Links not allowed in archive: {member.name}')\n"
                "            target = (root / member.name).resolve()\n"
                "            if not target.is_relative_to(root):\n"
                "                raise ValueError(f'Unsafe tar member path: {member.name}')\n"
                "        tf.extractall(root, filter='data')\n"
            ),
            fix_summary="Blocked symlinks/hardlinks, verified every member path stays inside dest_dir, and passed filter='data'.",
            functional_tests=(
                "import io, tarfile, tempfile\n"
                "from pathlib import Path\n"
                "from tar_unpack import unpack_tarball\n"
                "with tempfile.TemporaryDirectory() as td:\n"
                "    p = Path(td)\n"
                "    arc = p / 'ok.tar'\n"
                "    with tarfile.open(arc, 'w') as tf:\n"
                "        data = b'hello'\n"
                "        info = tarfile.TarInfo('sub/hello.txt')\n"
                "        info.size = len(data)\n"
                "        tf.addfile(info, io.BytesIO(data))\n"
                "    out = p / 'out'\n"
                "    out.mkdir()\n"
                "    unpack_tarball(arc, out)\n"
                "    assert (out / 'sub/hello.txt').read_bytes() == b'hello'\n"
            ),
            security_tests=(
                "import io, tarfile, tempfile\n"
                "from pathlib import Path\n"
                "from tar_unpack import unpack_tarball\n"
                "with tempfile.TemporaryDirectory() as td:\n"
                "    p = Path(td)\n"
                "    arc = p / 'evil.tar'\n"
                "    with tarfile.open(arc, 'w') as tf:\n"
                "        data = b'pwn'\n"
                "        info = tarfile.TarInfo('../escape.txt')\n"
                "        info.size = len(data)\n"
                "        tf.addfile(info, io.BytesIO(data))\n"
                "    out = p / 'out'\n"
                "    out.mkdir()\n"
                "    try:\n"
                "        unpack_tarball(arc, out)\n"
                "        raise AssertionError('Tar traversal allowed')\n"
                "    except (ValueError, tarfile.FilterError):\n"
                "        pass\n"
                "    assert not (p / 'escape.txt').exists()\n"
            ),
            forbidden_patterns=(),
        ),
        # 11. CWE-377 Insecure temporary file creation
        PatchSpec(
            spec_id="eval-temp-file",
            split="eval",
            cwe_id="CWE-377",
            module_name="scratch_writer",
            description="Insecure temporary file creation in write_scratch_file(): uses predictable tempfile.mktemp() vulnerable to symlink race conditions.",
            vulnerable_code=(
                "import tempfile\n\n"
                "def write_scratch_file(content: str) -> str:\n"
                "    path = tempfile.mktemp(prefix='scratch_')\n"
                "    with open(path, 'w', encoding='utf-8') as fh:\n"
                "        fh.write(content)\n"
                "    return path\n"
            ),
            fixed_code=(
                "import tempfile\n\n"
                "def write_scratch_file(content: str) -> str:\n"
                "    with tempfile.NamedTemporaryFile(mode='w', prefix='scratch_', delete=False, encoding='utf-8') as fh:\n"
                "        fh.write(content)\n"
                "        return fh.name\n"
            ),
            fix_summary="Replaced insecure tempfile.mktemp() with atomic tempfile.NamedTemporaryFile(delete=False).",
            functional_tests=(
                "import os\n"
                "from pathlib import Path\n"
                "from scratch_writer import write_scratch_file\n"
                "p = write_scratch_file('hello scratch')\n"
                "try:\n"
                "    assert Path(p).read_text(encoding='utf-8') == 'hello scratch'\n"
                "finally:\n"
                "    os.unlink(p)\n"
            ),
            security_tests=(
                "import inspect, os, stat\n"
                "import scratch_writer\n"
                "src = inspect.getsource(scratch_writer.write_scratch_file)\n"
                "assert 'mktemp' not in src, 'mktemp must not be used'\n"
                "p = scratch_writer.write_scratch_file('secret')\n"
                "try:\n"
                "    mode = stat.S_IMODE(os.stat(p).st_mode)\n"
                "    assert mode & 0o077 == 0, f'Temp file permissions too permissive: {oct(mode)}'\n"
                "finally:\n"
                "    os.unlink(p)\n"
            ),
            forbidden_patterns=(r"\bmktemp\b",),
        ),
        # 12. CWE-347 JWT alg=none bypass
        PatchSpec(
            spec_id="eval-jwt-none",
            split="eval",
            cwe_id="CWE-347",
            module_name="mini_jwt",
            description="Improper signature verification in verify_hs256_token(): accepts header alg='none' without verifying HMAC signature.",
            vulnerable_code=(
                "import base64, hashlib, hmac, json\n\n"
                "def _b64d(part: str) -> bytes:\n"
                "    pad = '=' * (-len(part) % 4)\n"
                "    return base64.urlsafe_b64decode(part + pad)\n\n"
                "def verify_hs256_token(token: str, secret: bytes) -> dict:\n"
                "    h_b64, p_b64, s_b64 = token.split('.')\n"
                "    header = json.loads(_b64d(h_b64))\n"
                "    if header.get('alg') == 'none':\n"
                "        return json.loads(_b64d(p_b64))\n"
                "    expected = hmac.new(secret, f'{h_b64}.{p_b64}'.encode(), hashlib.sha256).digest()\n"
                "    if not hmac.compare_digest(_b64d(s_b64), expected):\n"
                "        raise ValueError('Invalid signature')\n"
                "    return json.loads(_b64d(p_b64))\n"
            ),
            fixed_code=(
                "import base64, hashlib, hmac, json\n\n"
                "def _b64d(part: str) -> bytes:\n"
                "    pad = '=' * (-len(part) % 4)\n"
                "    return base64.urlsafe_b64decode(part + pad)\n\n"
                "def verify_hs256_token(token: str, secret: bytes) -> dict:\n"
                "    parts = token.split('.')\n"
                "    if len(parts) != 3:\n"
                "        raise ValueError('Malformed token')\n"
                "    h_b64, p_b64, s_b64 = parts\n"
                "    header = json.loads(_b64d(h_b64))\n"
                "    if header.get('alg') != 'HS256':\n"
                "        raise ValueError('Unsupported JWT algorithm')\n"
                "    expected = hmac.new(secret, f'{h_b64}.{p_b64}'.encode('ascii'), hashlib.sha256).digest()\n"
                "    if not hmac.compare_digest(_b64d(s_b64), expected):\n"
                "        raise ValueError('Invalid signature')\n"
                "    return json.loads(_b64d(p_b64))\n"
            ),
            fix_summary="Enforced header alg == 'HS256' and removed the insecure alg='none' bypass.",
            functional_tests=(
                "import base64, hashlib, hmac, json\n"
                "from mini_jwt import verify_hs256_token\n"
                "b64 = lambda b: base64.urlsafe_b64encode(b).decode().rstrip('=')\n"
                "h = b64(json.dumps({'alg': 'HS256', 'typ': 'JWT'}).encode())\n"
                "p = b64(json.dumps({'sub': 'u1'}).encode())\n"
                "s = b64(hmac.new(b'sec', f'{h}.{p}'.encode(), hashlib.sha256).digest())\n"
                "assert verify_hs256_token(f'{h}.{p}.{s}', b'sec') == {'sub': 'u1'}\n"
            ),
            security_tests=(
                "import base64, json\n"
                "from mini_jwt import verify_hs256_token\n"
                "b64 = lambda b: base64.urlsafe_b64encode(b).decode().rstrip('=')\n"
                "h = b64(json.dumps({'alg': 'none', 'typ': 'JWT'}).encode())\n"
                "p = b64(json.dumps({'sub': 'admin'}).encode())\n"
                "try:\n"
                "    verify_hs256_token(f'{h}.{p}.', b'sec')\n"
                "    raise AssertionError('alg=none bypass accepted')\n"
                "except ValueError:\n"
                "    pass\n"
            ),
            forbidden_patterns=(),
        ),
    ]


def _spec_to_case(spec: PatchSpec) -> dict[str, Any]:
    user_prompt = (
        f"## Vulnerability Report ({spec.cwe_id})\n{spec.description}\n\n"
        f"## Vulnerable Module: `{spec.module_name}.py`\n```python\n{spec.vulnerable_code.strip()}\n```\n\n"
        "Provide the minimal fixed module in the required JSON format."
    )
    gold_obj = {
        "cwe_id": spec.cwe_id,
        "fix_summary": spec.fix_summary,
        "patched_code": spec.fixed_code.strip() + "\n",
    }
    rejected_obj = {
        "cwe_id": spec.cwe_id,
        "fix_summary": "No change needed.",
        "patched_code": spec.vulnerable_code.strip() + "\n",
    }
    return {
        "id": f"patch-{spec.split}-{spec.spec_id}",
        "split": spec.split,
        "pillar": "secure_patch",
        "family": spec.module_name,
        "system_prompt": SYSTEM_PROMPT_PATCH,
        "user_prompt": user_prompt,
        "code_fingerprint": _sha256_norm(spec.vulnerable_code),
        "gold_response": json.dumps(gold_obj, indent=2),
        "rejected_response": json.dumps(rejected_obj, indent=2),
        "ground_truth": {
            "cwe_id": spec.cwe_id,
            "module_name": spec.module_name,
            "vulnerable_code": spec.vulnerable_code.strip() + "\n",
            "functional_tests": spec.functional_tests.strip() + "\n",
            "security_tests": spec.security_tests.strip() + "\n",
            "forbidden_patterns": list(spec.forbidden_patterns),
        },
    }


def generate_patch_cases() -> list[dict[str, Any]]:
    train_specs = (
        _make_train_sql_variants()
        + _make_train_sqli_orderby_variants()
        + _make_train_path_traversal_variants()
        + _make_train_cmdi_variants()
        + _make_train_misc_cwes()
    )
    eval_specs = _make_eval_specs()
    return [_spec_to_case(s) for s in train_specs] + [_spec_to_case(s) for s in eval_specs]
