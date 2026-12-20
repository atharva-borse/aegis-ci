from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import sqlite3
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.db import (
    db_backend_mode,
    search_learned_fixes_rows,
    upsert_learned_fix_row,
)
from agent.storage import resolve_storage_path

ZIP_UPLOAD_MAX_BYTES = 250 * 1024 * 1024
ZIP_EXTRACT_MAX_BYTES = 250 * 1024 * 1024
ZIP_MAX_ENTRIES = 20_000
GITHUB_ZIPBALL_MAX_BYTES = 120 * 1024 * 1024
GITHUB_EXTRACT_MAX_BYTES = 80 * 1024 * 1024
GITHUB_MAX_ENTRIES = 12_000
GITHUB_REPO_RE = re.compile(r"^https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)/?$")

DEFAULT_UPGRADE_RULES = (
    (
        "AUTO_TEST_SYNTHESIZER",
        "Auto-Test Synthesizer Rule",
        "When an uploaded ZIP/repo/custom code exits pytest with code 5 (zero collected tests), synthesize starter pytest cases before locking SHA-256 hashes.",
    ),
    (
        "IMPORT_ALIAS_SHIM",
        "Import Alias Shim Rule",
        "When pytest raises ModuleNotFoundError for a local module stem located in a nested folder, inject an isolated shim inside the temporary sandbox without altering locked test files.",
    ),
    (
        "CRITIC_CALIBRATION",
        "Critic Calibration Rule",
        "Record speculative out-of-spec edge cases as advisory warnings instead of falsely failing valid patches.",
    ),
    (
        "SYNTAX_SURGICAL_REPAIR",
        "Syntax & AST Pre-Repair Rule",
        "Parse broken Python modules with AST diagnostics to pinpoint exact line/column syntax errors before patching.",
    ),
    (
        "ASYNC_AND_FIXTURE_RECOVERY",
        "Async & Plugin Fixture Recovery",
        "Detect stripped pytest plugin/fixture errors (anyio, asyncio_mode) and automatically recover test execution.",
    ),
    (
        "DEPENDENCY_FALLBACK_SHIM",
        "Zero-Install Dependency Fallback",
        "Guide patcher to inject clean try/except ImportError fallbacks when optional third-party libraries are absent.",
    ),
    (
        "MULTI_FILE_BLAST_GUARD",
        "Cross-Module Blast-Radius Guard",
        "Coordinate sequential multi-file patching while validating all previously solved sub-suites against regressions.",
    ),
    (
        "FAST_SUITE_SCOPING",
        "Fast Suite Scoping & Timeout Recovery",
        "Scope suites with >20 test files to prioritized unit tests and fall back to shortest smoke tests on 22s pytest timeouts.",
    ),
    (
        "FIXTURE_EXT_ALLOWANCE",
        "Template & Fixture Extraction Guard",
        "Preserve test template/spec fixtures (.tpl, .j2, .jinja, .jinja2, .docopt, .tmpl, .rst) safely during ZIP and GitHub extraction.",
    ),
    (
        "PYTEST_COMPAT_SHIM",
        "Pytest Legacy Conftest Recovery",
        "Detect legacy conftest hooks (PluginValidationError / pytest_collect_file) and auto-recover collection cleanly with --noconftest.",
    ),
    (
        "AUTO_TICKET_SOLUTION_SYNC",
        "Auto-Ticket Solution Registration",
        "Automatically register escalated runs into the Ticket Upgrade Queue and synchronize verified recovery rules into FTS5 memory.",
    ),
    (
        "FAST_LARGE_ARCHIVE_PRUNING",
        "100+ MB Large Buggy ZIP Streamer",
        "Stream 100+ MB archives by prioritizing configs, tests, fixtures, and bounded source modules while pruning oversized filler blobs.",
    ),
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _db_path(db_path: str | Path | None = None) -> Path:
    if db_path is not None:
        p = Path(db_path).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    return Path(resolve_storage_path("AEGIS_SELF_UPGRADE_DB", "self_upgrade.db"))


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = _db_path(db_path)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS learned_fixes_fts USING fts5(
            pattern_id UNINDEXED,
            source_type,
            error_signature,
            ast_pattern,
            root_cause,
            verified_diff,
            approved_count UNINDEXED,
            updated_at UNINDEXED
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS learned_fixes_meta (
            pattern_id TEXT PRIMARY KEY,
            dedupe_key TEXT UNIQUE NOT NULL,
            source_type TEXT NOT NULL,
            error_signature TEXT NOT NULL,
            ast_pattern TEXT NOT NULL,
            root_cause TEXT NOT NULL,
            verified_diff TEXT NOT NULL,
            approved_count INTEGER NOT NULL DEFAULT 1,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS upgrade_rules (
            rule_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            description TEXT NOT NULL,
            enabled INTEGER NOT NULL DEFAULT 1,
            trigger_count INTEGER NOT NULL DEFAULT 0,
            last_triggered_at TEXT NOT NULL DEFAULT ''
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS failure_telemetry (
            category TEXT PRIMARY KEY,
            failure_count INTEGER NOT NULL DEFAULT 0,
            recovered_count INTEGER NOT NULL DEFAULT 0,
            last_seen_at TEXT NOT NULL DEFAULT ''
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS ticket_upgrade_queue (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_id TEXT NOT NULL,
            category TEXT NOT NULL,
            failed_stage TEXT NOT NULL,
            pattern_category TEXT NOT NULL,
            summary TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'QUEUED',
            created_at TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS failed_patterns_fts USING fts5(
            error_signature,
            target_file,
            failed_approach,
            failure_reason,
            recorded_at UNINDEXED
        )
        """
    )
    for rule_id, title, desc in DEFAULT_UPGRADE_RULES:
        conn.execute(
            """
            INSERT OR IGNORE INTO upgrade_rules (rule_id, title, description, enabled, trigger_count, last_triggered_at)
            VALUES (?, ?, ?, 1, 0, '')
            """,
            (rule_id, title, desc),
        )
    conn.commit()
    return conn


def _sanitize_fts_query(query_text: str) -> str:
    tokens = [
        tok
        for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", (query_text or "").lower())
        if tok not in {"the", "and", "for", "with", "from", "test", "line", "file", "error", "none"}
    ]
    seen: list[str] = []
    for tok in tokens:
        if tok not in seen:
            seen.append(tok)
        if len(seen) >= 8:
            break
    if not seen:
        return ""
    return " OR ".join(f'"{t}"' for t in seen)


def upsert_learned_pattern(
    *,
    source_type: str,
    error_signature: str,
    ast_pattern: str,
    root_cause: str,
    verified_diff: str,
    db_path: str | Path | None = None,
) -> str:
    """Insert or reinforce a verified fix pattern in learned_fixes_fts."""
    sig = (error_signature or "TestFailure").strip()[:200]
    ast_pat = (ast_pattern or "").strip()[:300]
    rc = (root_cause or "").strip()[:600]
    diff = (verified_diff or "").strip()[:4000]
    dedupe_key = hashlib.sha256(f"{sig}|{ast_pat}|{rc[:160]}".encode("utf-8")).hexdigest()[:24]
    now = _utc_now()

    conn = _connect(db_path)
    try:
        existing = conn.execute(
            "SELECT pattern_id, approved_count FROM learned_fixes_meta WHERE dedupe_key = ?",
            (dedupe_key,),
        ).fetchone()
        if existing:
            pid = existing["pattern_id"]
            new_count = int(existing["approved_count"]) + 1
            conn.execute(
                """
                UPDATE learned_fixes_meta
                SET approved_count = ?, verified_diff = ?, updated_at = ?
                WHERE pattern_id = ?
                """,
                (new_count, diff or "", now, pid),
            )
            conn.execute("DELETE FROM learned_fixes_fts WHERE pattern_id = ?", (pid,))
            conn.execute(
                """
                INSERT INTO learned_fixes_fts (
                    pattern_id, source_type, error_signature, ast_pattern,
                    root_cause, verified_diff, approved_count, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (pid, source_type, sig, ast_pat, rc, diff, str(new_count), now),
            )
            conn.commit()
            try:
                upsert_learned_fix_row(
                    pattern_id=pid,
                    source_type=source_type,
                    error_signature=sig,
                    ast_pattern=ast_pat,
                    root_cause=rc,
                    verified_diff=diff,
                    custom_dir=Path(db_path).resolve().parent if db_path is not None else None,
                )
            except Exception:
                pass
            return pid

        pid = f"pat_{secrets.token_hex(5)}"
        conn.execute(
            """
            INSERT INTO learned_fixes_meta (
                pattern_id, dedupe_key, source_type, error_signature,
                ast_pattern, root_cause, verified_diff, approved_count, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
            """,
            (pid, dedupe_key, source_type, sig, ast_pat, rc, diff, now),
        )
        conn.execute(
            """
            INSERT INTO learned_fixes_fts (
                pattern_id, source_type, error_signature, ast_pattern,
                root_cause, verified_diff, approved_count, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, '1', ?)
            """,
            (pid, source_type, sig, ast_pat, rc, diff, now),
        )
        conn.commit()
        try:
            upsert_learned_fix_row(
                pattern_id=pid,
                source_type=source_type,
                error_signature=sig,
                ast_pattern=ast_pat,
                root_cause=rc,
                verified_diff=diff,
                custom_dir=Path(db_path).resolve().parent if db_path is not None else None,
            )
        except Exception:
            pass
        return pid
    finally:
        conn.close()


def search_learned_patterns(
    query_text: str,
    limit: int = 3,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Query learned_fixes (Postgres TSVECTOR or SQLite FTS5) for closest fix patterns."""
    if db_path is None and db_backend_mode() == "postgres":
        try:
            pg_rows = search_learned_fixes_rows(query_text, limit=limit)
            if pg_rows:
                return [
                    {
                        "pattern_id": r["pattern_id"],
                        "source_type": r["source_type"],
                        "error_type": r["error_signature"],
                        "ast_pattern": r["ast_pattern"],
                        "root_cause": r["root_cause"],
                        "fix_pattern": (r.get("verified_diff") or r["root_cause"])[:320],
                        "approved_count": int(r.get("approved_count") or 1),
                    }
                    for r in pg_rows
                ]
        except Exception:
            pass
    fts_expr = _sanitize_fts_query(query_text)
    if not fts_expr:
        return []
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT pattern_id, source_type, error_signature, ast_pattern,
                   root_cause, verified_diff, approved_count, updated_at
            FROM learned_fixes_fts
            WHERE learned_fixes_fts MATCH ?
            ORDER BY bm25(learned_fixes_fts)
            LIMIT ?
            """,
            (fts_expr, limit),
        ).fetchall()
    except sqlite3.Error:
        rows = []
    finally:
        conn.close()

    return [
        {
            "pattern_id": r["pattern_id"],
            "source_type": r["source_type"],
            "error_type": r["error_signature"],
            "ast_pattern": r["ast_pattern"],
            "root_cause": r["root_cause"],
            "fix_pattern": (r["verified_diff"] or r["root_cause"])[:320],
            "approved_count": int(r["approved_count"] or 1),
            "updated_at": r["updated_at"],
            "source": "fts5_self_upgrade",
        }
        for r in rows
    ]


def classify_failure_category(text: str) -> str:
    """Classify an escalation or ticket into one of the 6 Meta-Diagnostics buckets."""
    low = (text or "").lower()
    if any(k in low for k in ("modulenotfounderror", "importerror", "import file mismatch", "no module named")):
        return "IMPORT_MISMATCH"
    if any(k in low for k in ("collected 0 items", "no tests ran", "exit code 5", "no test")):
        return "MISSING_TESTS"
    if any(k in low for k in ("syntaxerror", "indentationerror", "invalid syntax")):
        return "SYNTAX_ERROR"
    if any(k in low for k in ("critic", "adversarial", "edge-case")):
        return "CRITIC_OVERSTRICT"
    if any(k in low for k in ("blocked", "zip-slip", "traversal", "exceeds", "sandbox")):
        return "SANDBOX_BLOCK"
    return "ENV_OR_QUOTA"


def classify_and_record_failure(
    summary_or_logs: str,
    *,
    db_path: str | Path | None = None,
) -> str:
    """Classify failure text and increment failure_telemetry."""
    category = classify_failure_category(summary_or_logs)
    now = _utc_now()
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO failure_telemetry (category, failure_count, recovered_count, last_seen_at)
            VALUES (?, 1, 0, ?)
            ON CONFLICT(category) DO UPDATE SET
                failure_count = failure_count + 1,
                last_seen_at = excluded.last_seen_at
            """,
            (category, now),
        )
        conn.commit()
    finally:
        conn.close()
    return category


def record_escalation_recovery(
    category_or_text: str,
    *,
    db_path: str | Path | None = None,
) -> None:
    """Increment escalation-to-heal recovery count for Meta-Diagnostics."""
    category = classify_failure_category(category_or_text)
    now = _utc_now()
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO failure_telemetry (category, failure_count, recovered_count, last_seen_at)
            VALUES (?, 0, 1, ?)
            ON CONFLICT(category) DO UPDATE SET
                recovered_count = recovered_count + 1,
                last_seen_at = excluded.last_seen_at
            """,
            (category, now),
        )
        conn.commit()
    finally:
        conn.close()


def record_rule_hit(rule_id: str, *, db_path: str | Path | None = None) -> None:
    """Increment trigger counter for one of the active self-healing rules."""
    now = _utc_now()
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            UPDATE upgrade_rules
            SET trigger_count = trigger_count + 1, last_triggered_at = ?
            WHERE rule_id = ?
            """,
            (now, rule_id),
        )
        conn.commit()
    finally:
        conn.close()


def enqueue_ticket_pattern(
    *,
    ticket_id: str,
    category: str,
    failed_stage: str,
    trace_tail: str,
    auto_diagnosis: str,
    db_path: str | Path | None = None,
) -> str:
    """Queue a user ticket into ticket_upgrade_queue and update telemetry."""
    pattern_cat = classify_failure_category(f"{category} {failed_stage} {trace_tail}")
    now = _utc_now()
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO ticket_upgrade_queue (
                ticket_id, category, failed_stage, pattern_category, summary, status, created_at
            ) VALUES (?, ?, ?, ?, ?, 'QUEUED', ?)
            """,
            (
                ticket_id,
                category[:80],
                failed_stage[:80],
                pattern_cat,
                auto_diagnosis[:500],
                now,
            ),
        )
        conn.execute(
            """
            INSERT INTO failure_telemetry (category, failure_count, recovered_count, last_seen_at)
            VALUES (?, 1, 0, ?)
            ON CONFLICT(category) DO UPDATE SET
                failure_count = failure_count + 1,
                last_seen_at = excluded.last_seen_at
            """,
            (pattern_cat, now),
        )
        conn.commit()
    finally:
        conn.close()
    return pattern_cat


def auto_apply_runtime_solution(
    *,
    rule_id: str,
    error_signature: str,
    root_cause: str,
    verified_diff: str,
    db_path: str | Path | None = None,
) -> str:
    """Promote a successful Self-Upgrade runtime recovery into FTS5 memory and mark matching queue items AUTO-APPLIED."""
    record_rule_hit(rule_id, db_path=db_path)
    record_escalation_recovery(f"{rule_id} {error_signature}", db_path=db_path)
    cat = classify_failure_category(f"{rule_id} {error_signature}")
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            UPDATE ticket_upgrade_queue
            SET status = 'AUTO-APPLIED'
            WHERE status = 'QUEUED' AND pattern_category = ?
            """,
            (cat,),
        )
        conn.commit()
    finally:
        conn.close()
    return upsert_learned_pattern(
        source_type="self_upgrade_rule",
        error_signature=error_signature,
        ast_pattern=rule_id,
        root_cause=root_cause,
        verified_diff=verified_diff,
        db_path=db_path,
    )


def get_self_upgrade_status(db_path: str | Path | None = None) -> dict[str, Any]:
    """Return live FTS5 learning stats, active rules, telemetry, and ticket upgrade queue."""
    conn = _connect(db_path)
    try:
        total_patterns = int(
            conn.execute("SELECT COUNT(*) FROM learned_fixes_meta").fetchone()[0]
        )
        recent_patterns = [
            dict(r)
            for r in conn.execute(
                """
                SELECT pattern_id, source_type, error_signature, ast_pattern,
                       root_cause, approved_count, updated_at
                FROM learned_fixes_meta
                ORDER BY updated_at DESC
                LIMIT 20
                """
            ).fetchall()
        ]
        rules = [
            dict(r)
            for r in conn.execute(
                "SELECT rule_id, title, description, enabled, trigger_count, last_triggered_at FROM upgrade_rules"
            ).fetchall()
        ]
        telemetry_rows = [
            dict(r)
            for r in conn.execute(
                "SELECT category, failure_count, recovered_count, last_seen_at FROM failure_telemetry ORDER BY failure_count DESC"
            ).fetchall()
        ]
        queue_rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT ticket_id, category, failed_stage, pattern_category, summary, status, created_at
                FROM ticket_upgrade_queue
                ORDER BY id DESC
                LIMIT 20
                """
            ).fetchall()
        ]
    finally:
        conn.close()

    total_recoveries = sum(int(t["recovered_count"]) for t in telemetry_rows) + sum(
        int(r["trigger_count"]) for r in rules
    )
    conn2 = _connect(db_path)
    try:
        total_anti = int(
            conn2.execute("SELECT COUNT(*) FROM failed_patterns_fts").fetchone()[0]
        )
    finally:
        conn2.close()
    return {
        "total_learned_patterns": total_patterns,
        "total_anti_patterns": total_anti,
        "escalation_to_heal_recoveries": total_recoveries,
        "model_providers": {
            "gemini": bool(os.getenv("GEMINI_API_KEY", "").strip()),
            "claude": bool(os.getenv("ANTHROPIC_API_KEY", "").strip()),
            "openai": bool(os.getenv("OPENAI_API_KEY", "").strip()),
        },
        "active_rules": rules,
        "recent_patterns": recent_patterns,
        "failure_telemetry": telemetry_rows,
        "ticket_upgrade_queue": queue_rows,
    }


def record_anti_pattern(
    *,
    error_signature: str,
    target_file: str,
    failed_approach: str,
    failure_reason: str,
    db_path: str | Path | None = None,
) -> None:
    """Record failed patch attempts in FTS5 so future runs avoid repeating broken approaches."""
    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO failed_patterns_fts (
                error_signature, target_file, failed_approach, failure_reason, recorded_at
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                (error_signature or "TestFailure")[:120],
                (target_file or "")[:160],
                (failed_approach or "")[:400],
                (failure_reason or "")[:500],
                _utc_now(),
            ),
        )
        conn.commit()
    finally:
        conn.close()


def search_anti_patterns(
    query_text: str,
    limit: int = 2,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Query failed_patterns_fts for previously failed approaches to avoid repeating."""
    fts_expr = _sanitize_fts_query(query_text)
    if not fts_expr:
        return []
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT error_signature, target_file, failed_approach, failure_reason, recorded_at
            FROM failed_patterns_fts
            WHERE failed_patterns_fts MATCH ?
            ORDER BY bm25(failed_patterns_fts)
            LIMIT ?
            """,
            (fts_expr, limit),
        ).fetchall()
    except sqlite3.Error:
        rows = []
    finally:
        conn.close()
    return [dict(r) for r in rows]


def safe_extract_repo_zip(
    zip_path: Path,
    dest_dir: Path,
    *,
    max_uncompressed_bytes: int = ZIP_EXTRACT_MAX_BYTES,
    max_entries: int = ZIP_MAX_ENTRIES,
) -> list[str]:
    """Safely extract .zip archives rejecting zip-slip traversal and zip bombs."""
    dest_root = dest_dir.resolve()
    skip_parts = {
        ".git", ".venv", "venv", "node_modules", "__pycache__",
        ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", "dist", "build", "__MACOSX", "env_cache",
    }
    fixture_exts = {".tpl", ".j2", ".jinja", ".jinja2", ".docopt", ".tmpl", ".rst"}
    allowed_exts = {
        ".py", ".ini", ".toml", ".cfg", ".txt", ".md", ".json", ".yaml", ".yml",
        ".csv", ".sql", ".html", ".htm", ".xml", *fixture_exts,
    }
    extracted_fixture = False

    extracted: list[str] = []
    try:
        zf = zipfile.ZipFile(zip_path, "r")
    except (zipfile.BadZipFile, OSError, EOFError, zlib.error) as exc:
        raise ValueError(f"Invalid or corrupted ZIP archive: {exc}") from exc

    with zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        raw_names: list[str] = []
        for info in infos:
            if "\x00" in info.filename or any(ord(ch) < 32 for ch in info.filename):
                raise ValueError("Unsafe control characters detected in archive entry name.")
            norm = info.filename.replace("\\", "/")
            if norm.startswith("/") or ".." in norm.split("/") or re.match(r"^[A-Za-z]:", norm):
                raise ValueError(f"Unsafe path detected in archive: '{info.filename}'.")
            raw_names.append(norm)

        top_dirs = {n.split("/", 1)[0] for n in raw_names if "/" in n}
        strip_top = len(top_dirs) == 1 and all("/" in n for n in raw_names)

        total_declared = sum(max(0, int(i.file_size)) for i in infos)
        if total_declared > max_uncompressed_bytes:
            raise ValueError(
                f"Extracted archive exceeds {max_uncompressed_bytes // (1024 * 1024)} MB limit."
            )

        skip_docs_large = len(raw_names) > 500 or total_declared > 25 * 1024 * 1024
        pruned_large = False
        large_repo_skip_dirs = {
            "docs", "doc", "docs_src", "examples", "example", "cookbook",
            "notebooks", "benchmarks", ".github", "fixtures", "assets",
        }
        config_names = {"requirements.txt", "pytest.ini", "pyproject.toml", "setup.cfg", "setup.py"}

        def _entry_priority(pair: tuple[zipfile.ZipInfo, str]) -> tuple[int, int, str]:
            info, raw = pair
            rel = raw.split("/", 1)[1] if (strip_top and "/" in raw) else raw
            low = rel.lower()
            name = low.rsplit("/", 1)[-1]
            if name in config_names:
                return (0, len(rel), rel)
            if name.startswith("test_") or name.endswith("_test.py") or "tests/" in low or "test/" in low:
                return (1, info.file_size, rel)
            if low.endswith(".py") and info.file_size <= 512 * 1024:
                return (2, info.file_size, rel)
            if low.endswith(".py"):
                return (3, info.file_size, rel)
            return (4, info.file_size, rel)

        ordered_entries = (
            sorted(zip(infos, raw_names), key=_entry_priority)
            if skip_docs_large
            else list(zip(infos, raw_names))
        )
        soft_py_cap = 45 * 1024 * 1024
        total_bytes = 0
        for info, raw in ordered_entries:
            rel = raw.split("/", 1)[1] if (strip_top and "/" in raw) else raw
            parts = [p for p in rel.split("/") if p]
            if not parts or any(p in skip_parts for p in parts):
                continue
            if skip_docs_large and any(p.lower() in large_repo_skip_dirs for p in parts):
                pruned_large = True
                continue
            ext = Path(parts[-1]).suffix.lower()
            is_test_file = (
                parts[-1].startswith("test_")
                or parts[-1].endswith("_test.py")
                or any(p.lower() in ("test", "tests") for p in parts[:-1])
            )
            is_test_fixture = (
                ext in fixture_exts
                and info.file_size <= 512 * 1024
                and any("test" in p.lower() for p in parts[:-1])
            )
            if skip_docs_large:
                if (
                    ext != ".py"
                    and not is_test_fixture
                    and parts[-1] not in config_names
                ):
                    pruned_large = True
                    continue
                if total_declared > 35 * 1024 * 1024 and not is_test_file and parts[-1] not in config_names:
                    if info.file_size > 1_024 * 1024 or total_bytes >= soft_py_cap:
                        pruned_large = True
                        continue
            elif ext and ext not in allowed_exts and parts[-1] not in {"requirements.txt", "pytest.ini", "pyproject.toml", "setup.cfg"}:
                continue
            if ext in fixture_exts:
                extracted_fixture = True

            if len(extracted) >= max_entries:
                raise ValueError(f"Archive exceeds {max_entries} extracted files.")
            if info.file_size > max_uncompressed_bytes or (total_bytes + info.file_size) > max_uncompressed_bytes:
                raise ValueError(
                    f"Extracted archive exceeds {max_uncompressed_bytes // (1024 * 1024)} MB limit."
                )

            out_path = (dest_root / rel).resolve()
            if not out_path.is_relative_to(dest_root):
                raise ValueError(f"Unsafe path detected in archive: '{info.filename}'.")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with zf.open(info) as src, open(out_path, "wb") as dst:
                    while True:
                        chunk = src.read(65536)
                        if not chunk:
                            break
                        total_bytes += len(chunk)
                        if total_bytes > max_uncompressed_bytes:
                            raise ValueError(
                                f"Extracted archive exceeds {max_uncompressed_bytes // (1024 * 1024)} MB limit."
                            )
                        dst.write(chunk)
            except ValueError:
                out_path.unlink(missing_ok=True)
                raise
            except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError, OSError, UnicodeDecodeError) as exc:
                out_path.unlink(missing_ok=True)
                raise ValueError(f"Corrupted ZIP entry '{info.filename}': {exc}") from exc
            extracted.append(rel)
    if extracted_fixture:
        try:
            record_rule_hit("FIXTURE_EXT_ALLOWANCE")
        except Exception:
            pass
    if pruned_large:
        try:
            auto_apply_runtime_solution(
                rule_id="FAST_LARGE_ARCHIVE_PRUNING",
                error_signature="LargeArchive>25MB",
                root_cause="Streamed and pruned filler blobs from >25MB archive while preserving runnable tests and configs",
                verified_diff="Prioritized config + test_*.py + <=512KB modules under 45MB workspace ceiling",
            )
        except Exception:
            pass
    return extracted


def _github_repo_metadata(owner: str, repo: str, timeout_s: int = 8) -> dict[str, Any]:
    """Fetch lightweight repository size and default_branch metadata from GitHub REST API."""
    url = f"https://api.github.com/repos/{owner}/{repo}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "AegisCI/1.0", "Accept": "application/vnd.github+json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return {}


def _sparse_download_github_python_files(
    owner: str,
    repo: str,
    branch: str,
    dest_dir: Path,
    *,
    max_files: int = 350,
    max_total_bytes: int = 25 * 1024 * 1024,
) -> list[str]:
    """Fetch prioritized Python source, test, and config files directly for huge monorepos (e.g. LangChain, FastAPI)."""
    tree_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{urllib.parse.quote(branch)}?recursive=1"
    req = urllib.request.Request(
        tree_url,
        headers={"User-Agent": "AegisCI/1.0", "Accept": "application/vnd.github+json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            tree_data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise ValueError(f"GitHub tree API returned HTTP {exc.code} for {owner}/{repo}.") from exc
    except Exception as exc:
        raise ValueError(f"Failed to inspect large repository structure: {exc}") from exc

    skip_dirs = {
        ".git", ".github", ".venv", "venv", "node_modules", "__pycache__",
        "docs", "doc", "docs_src", "examples", "example", "cookbook", "notebooks",
        "fixtures", "assets", "media", "dist", "build", "integration_tests", "scripts",
    }
    config_names = {"requirements.txt", "pytest.ini", "pyproject.toml", "setup.cfg", "setup.py"}
    pkg_slug = repo.lower().replace("-", "_")

    candidates: list[tuple[int, str]] = []
    for item in tree_data.get("tree") or []:
        if item.get("type") != "blob":
            continue
        rel = (item.get("path") or "").replace("\\", "/")
        size = int(item.get("size") or 0)
        if not rel or size <= 0 or size > 1024 * 1024:
            continue
        if rel.startswith("/") or ".." in rel.split("/") or re.match(r"^[A-Za-z]:", rel):
            continue
        parts = [p for p in rel.split("/") if p]
        if any(p.lower() in skip_dirs for p in parts):
            continue
        fname = parts[-1]
        if fname not in config_names and not fname.endswith(".py"):
            continue

        low = rel.lower()
        prio = 50
        if fname in config_names and len(parts) <= 3:
            prio = 1
        elif low.startswith(f"{pkg_slug}/") or "libs/core/" in low or low.startswith("src/"):
            prio = 5
        elif "unit_tests" in low or low.startswith("tests/") or fname.startswith("test_") or fname.endswith("_test.py"):
            prio = 10
        elif len(parts) <= 3:
            prio = 15
        prio += len(parts)
        candidates.append((prio, rel))

    if not candidates:
        raise ValueError(f"No Python files found in {owner}/{repo}.")

    candidates.sort(key=lambda x: (x[0], x[1]))
    selected = [rel for _, rel in candidates[:max_files]]
    dest_root = dest_dir.resolve()
    branch_enc = urllib.parse.quote(branch)

    def _fetch_one(rel_path: str) -> tuple[str, bytes | None]:
        encoded_path = "/".join(urllib.parse.quote(seg) for seg in rel_path.split("/"))
        raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch_enc}/{encoded_path}"
        r = urllib.request.Request(raw_url, headers={"User-Agent": "AegisCI/1.0"})
        try:
            with urllib.request.urlopen(r, timeout=10) as resp:
                return rel_path, resp.read(1024 * 1024 + 1)
        except Exception:
            return rel_path, None

    written: list[str] = []
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=10) as pool:
        for rel_path, content in pool.map(_fetch_one, selected):
            if not content or len(content) > 1024 * 1024:
                continue
            total_bytes += len(content)
            if total_bytes > max_total_bytes:
                break
            out_path = (dest_root / rel_path).resolve()
            if not out_path.is_relative_to(dest_root):
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(content)
            written.append(rel_path)

    if not written:
        raise ValueError(f"Unable to fetch Python source files from {owner}/{repo}.")
    return written


def fetch_github_repo_to_workspace(repo_url: str, dest_dir: Path) -> tuple[str, str, str]:
    """Fetch any public GitHub repo quickly (zipball <=120MB, or sparse Python fallback for large monorepos)."""
    owner, repo = validate_strict_github_repo_url(repo_url)
    meta = _github_repo_metadata(owner, repo)
    size_kb = int(meta.get("size") or 0)
    default_branch = str(meta.get("default_branch") or "main")

    if size_kb > 60_000:
        _sparse_download_github_python_files(owner, repo, default_branch, dest_dir)
        return owner, repo, "sparse_python_tree"

    fd, tmp_str = tempfile.mkstemp(prefix="aegis_repo_", suffix=".zip")
    os.close(fd)
    tmp_zip = Path(tmp_str)
    try:
        try:
            download_public_github_zipball(
                repo_url,
                tmp_zip,
                max_bytes=GITHUB_ZIPBALL_MAX_BYTES,
                timeout_s=22,
            )
            safe_extract_repo_zip(
                tmp_zip,
                dest_dir,
                max_uncompressed_bytes=GITHUB_EXTRACT_MAX_BYTES,
                max_entries=GITHUB_MAX_ENTRIES,
            )
            return owner, repo, "zipball"
        except ValueError as exc:
            if "exceeds" in str(exc).lower():
                shutil.rmtree(dest_dir, ignore_errors=True)
                dest_dir.mkdir(parents=True, exist_ok=True)
                _sparse_download_github_python_files(owner, repo, default_branch, dest_dir)
                return owner, repo, "sparse_python_tree"
            raise
    finally:
        tmp_zip.unlink(missing_ok=True)


def validate_strict_github_repo_url(repo_url: str) -> tuple[str, str]:
    """Enforce strict ^https://github.com/<owner>/<repo>/?$ and return (owner, repo)."""
    cleaned = (repo_url or "").strip()
    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]
    match = GITHUB_REPO_RE.match(cleaned)
    if not match:
        raise ValueError(
            "Invalid GitHub repository URL. Expected exact format: https://github.com/owner/repo"
        )
    owner, repo = match.groups()
    if ".." in owner or ".." in repo:
        raise ValueError("Invalid GitHub repository path.")
    return owner, repo


def download_public_github_zipball(
    repo_url: str,
    dest_zip: Path,
    *,
    max_bytes: int = ZIP_UPLOAD_MAX_BYTES,
    timeout_s: int = 20,
) -> tuple[str, str]:
    """Download https://github.com/{owner}/{repo}/archive/HEAD.zip safely without git."""
    owner, repo = validate_strict_github_repo_url(repo_url)
    candidates = [
        f"https://github.com/{owner}/{repo}/archive/HEAD.zip",
        f"https://github.com/{owner}/{repo}/archive/refs/heads/main.zip",
        f"https://github.com/{owner}/{repo}/archive/refs/heads/master.zip",
    ]
    last_err = "Public repository not found or inaccessible."
    for url in candidates:
        req = urllib.request.Request(url, headers={"User-Agent": "AegisCI/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp, open(dest_zip, "wb") as out_f:
                total = 0
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > max_bytes:
                        raise ValueError(
                            f"GitHub repository download exceeds {max_bytes // (1024 * 1024)} MB limit."
                        )
                    out_f.write(chunk)
            return owner, repo
        except urllib.error.HTTPError as exc:
            last_err = f"GitHub returned HTTP {exc.code} for {owner}/{repo}."
            continue
        except urllib.error.URLError as exc:
            raise ValueError(f"Could not reach GitHub: {exc.reason}") from exc
    raise ValueError(last_err)
