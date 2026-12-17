from __future__ import annotations

import hashlib
import os
import re
import secrets
import shutil
import sqlite3
import urllib.error
import urllib.request
import zipfile
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.storage import resolve_storage_path

ZIP_UPLOAD_MAX_BYTES = 15 * 1024 * 1024
ZIP_EXTRACT_MAX_BYTES = 40 * 1024 * 1024
ZIP_MAX_ENTRIES = 5_000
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
        return pid
    finally:
        conn.close()


def search_learned_patterns(
    query_text: str,
    limit: int = 3,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Query learned_fixes_fts for top matching historical fix patterns."""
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
    allowed_exts = {".py", ".ini", ".toml", ".cfg", ".txt", ".md", ".json", ".yaml", ".yml", ".csv", ".sql"}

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

        total_bytes = 0
        for info, raw in zip(infos, raw_names):
            rel = raw.split("/", 1)[1] if (strip_top and "/" in raw) else raw
            parts = [p for p in rel.split("/") if p]
            if not parts or any(p in skip_parts for p in parts):
                continue
            ext = Path(parts[-1]).suffix.lower()
            if ext and ext not in allowed_exts and parts[-1] not in {"requirements.txt", "pytest.ini", "pyproject.toml", "setup.cfg"}:
                continue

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
    return extracted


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
