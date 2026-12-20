from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from agent.storage import resolve_storage_path

_INIT_LOCK = threading.Lock()
_PG_POOL: Any = None
_PG_POOL_DSN = ""
_PG_MIGRATED = False


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _database_url() -> str:
    raw = os.getenv("DATABASE_URL", "").strip()
    if not raw:
        return ""
    if "sslmode=" not in raw and ("neon.tech" in raw or raw.startswith("postgres")):
        sep = "&" if "?" in raw else "?"
        raw = f"{raw}{sep}sslmode=require"
    return raw


def db_backend_mode() -> str:
    """Return 'postgres' when DATABASE_URL is configured, otherwise 'sqlite'."""
    return "postgres" if _database_url() else "sqlite"


def _sqlite_db_path(custom_dir: str | Path | None = None) -> Path:
    if custom_dir is not None:
        base = Path(custom_dir).resolve()
        base.mkdir(parents=True, exist_ok=True)
        return base / "aegis_v2.db"
    return Path(resolve_storage_path("AEGIS_V2_DB", "aegis_v2.db"))


def _get_pg_pool() -> Any:
    global _PG_POOL, _PG_POOL_DSN
    dsn = _database_url()
    if not dsn:
        return None
    with _INIT_LOCK:
        if _PG_POOL is not None and _PG_POOL_DSN == dsn:
            return _PG_POOL
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        if _PG_POOL is not None:
            try:
                _PG_POOL.close()
            except Exception:
                pass
        _PG_POOL = ConnectionPool(
            conninfo=dsn,
            min_size=1,
            max_size=5,
            timeout=15.0,
            kwargs={"prepare_threshold": None, "row_factory": dict_row},
            open=True,
        )
        _PG_POOL_DSN = dsn
        return _PG_POOL


def _init_sqlite_conn(conn: sqlite3.Connection) -> None:
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS orgs (
            org_id TEXT PRIMARY KEY,
            plan_tier TEXT NOT NULL DEFAULT 'free',
            credits_remaining INTEGER NOT NULL DEFAULT 10,
            created_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS usage_ledger (
            id TEXT PRIMARY KEY,
            org_id TEXT NOT NULL,
            delta INTEGER NOT NULL,
            reason TEXT NOT NULL,
            ref_id TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_usage_ledger_org ON usage_ledger(org_id, created_at);

        CREATE TABLE IF NOT EXISTS github_installations (
            installation_id TEXT PRIMARY KEY,
            org_id TEXT NOT NULL,
            account_login TEXT NOT NULL DEFAULT '',
            meta_json TEXT NOT NULL DEFAULT '{}',
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_github_inst_org ON github_installations(org_id);

        CREATE TABLE IF NOT EXISTS run_checkpoints (
            thread_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            status TEXT NOT NULL,
            state_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_run_checkpoints_user ON run_checkpoints(user_id, updated_at);

        CREATE TABLE IF NOT EXISTS debug_sessions (
            debug_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            thread_id TEXT NOT NULL DEFAULT '',
            scenario_id TEXT NOT NULL DEFAULT '',
            original_files_json TEXT NOT NULL DEFAULT '{}',
            healed_files_json TEXT NOT NULL DEFAULT '{}',
            unified_diff TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'RUNNING',
            test_integrity TEXT NOT NULL DEFAULT '',
            confidence_score INTEGER,
            artifact_zip_key TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_debug_sessions_user ON debug_sessions(user_id, updated_at);

        CREATE TABLE IF NOT EXISTS deep_research_reports (
            research_id TEXT PRIMARY KEY,
            debug_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            failure_category TEXT NOT NULL DEFAULT '',
            root_cause_summary TEXT NOT NULL DEFAULT '',
            ast_symbols_json TEXT NOT NULL DEFAULT '{}',
            recalled_patterns_json TEXT NOT NULL DEFAULT '[]',
            edge_case_risks_json TEXT NOT NULL DEFAULT '[]',
            recommended_strategy TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_research_user_debug ON deep_research_reports(user_id, debug_id);

        CREATE TABLE IF NOT EXISTS tickets (
            ticket_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            category TEXT NOT NULL,
            demo_worked TEXT NOT NULL,
            has_pytest_asserts TEXT NOT NULL,
            description TEXT NOT NULL,
            thread_id TEXT NOT NULL DEFAULT '',
            failed_stage TEXT NOT NULL DEFAULT '',
            running_files_json TEXT NOT NULL DEFAULT '[]',
            trace_tail TEXT NOT NULL DEFAULT '',
            screenshot_key TEXT NOT NULL DEFAULT '',
            auto_diagnosis TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'OPEN',
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_tickets_user ON tickets(user_id, created_at);

        CREATE TABLE IF NOT EXISTS learned_fixes (
            pattern_id TEXT PRIMARY KEY,
            source_type TEXT NOT NULL,
            error_signature TEXT NOT NULL,
            ast_pattern TEXT NOT NULL,
            root_cause TEXT NOT NULL,
            verified_diff TEXT NOT NULL,
            approved_count INTEGER NOT NULL DEFAULT 1,
            updated_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_learned_fixes_updated ON learned_fixes(updated_at);

        CREATE VIRTUAL TABLE IF NOT EXISTS learned_fixes_fts_v2 USING fts5(
            pattern_id UNINDEXED,
            source_type,
            error_signature,
            ast_pattern,
            root_cause,
            verified_diff,
            updated_at UNINDEXED
        );
        """
    )
    conn.commit()


def _migrate_pg(conn: Any) -> None:
    statements = [
        """
        CREATE TABLE IF NOT EXISTS orgs (
            org_id TEXT PRIMARY KEY,
            plan_tier TEXT NOT NULL DEFAULT 'free',
            credits_remaining INTEGER NOT NULL DEFAULT 10,
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """,
        """
        CREATE TABLE IF NOT EXISTS usage_ledger (
            id TEXT PRIMARY KEY,
            org_id TEXT NOT NULL,
            delta INTEGER NOT NULL,
            reason TEXT NOT NULL,
            ref_id TEXT NOT NULL DEFAULT '',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_usage_ledger_org ON usage_ledger(org_id, created_at DESC)",
        """
        CREATE TABLE IF NOT EXISTS github_installations (
            installation_id TEXT PRIMARY KEY,
            org_id TEXT NOT NULL,
            account_login TEXT NOT NULL DEFAULT '',
            meta_json TEXT NOT NULL DEFAULT '{}',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_github_inst_org ON github_installations(org_id)",
        """
        CREATE TABLE IF NOT EXISTS run_checkpoints (
            thread_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            status TEXT NOT NULL,
            state_json TEXT NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_run_checkpoints_user ON run_checkpoints(user_id, updated_at DESC)",
        """
        CREATE TABLE IF NOT EXISTS debug_sessions (
            debug_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            thread_id TEXT NOT NULL DEFAULT '',
            scenario_id TEXT NOT NULL DEFAULT '',
            original_files_json TEXT NOT NULL DEFAULT '{}',
            healed_files_json TEXT NOT NULL DEFAULT '{}',
            unified_diff TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'RUNNING',
            test_integrity TEXT NOT NULL DEFAULT '',
            confidence_score INTEGER,
            artifact_zip_key TEXT NOT NULL DEFAULT '',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_debug_sessions_user ON debug_sessions(user_id, updated_at DESC)",
        """
        CREATE TABLE IF NOT EXISTS deep_research_reports (
            research_id TEXT PRIMARY KEY,
            debug_id TEXT NOT NULL,
            user_id TEXT NOT NULL,
            failure_category TEXT NOT NULL DEFAULT '',
            root_cause_summary TEXT NOT NULL DEFAULT '',
            ast_symbols_json TEXT NOT NULL DEFAULT '{}',
            recalled_patterns_json TEXT NOT NULL DEFAULT '[]',
            edge_case_risks_json TEXT NOT NULL DEFAULT '[]',
            recommended_strategy TEXT NOT NULL DEFAULT '',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_research_user_debug ON deep_research_reports(user_id, debug_id)",
        """
        CREATE TABLE IF NOT EXISTS tickets (
            ticket_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            category TEXT NOT NULL,
            demo_worked TEXT NOT NULL,
            has_pytest_asserts TEXT NOT NULL,
            description TEXT NOT NULL,
            thread_id TEXT NOT NULL DEFAULT '',
            failed_stage TEXT NOT NULL DEFAULT '',
            running_files_json TEXT NOT NULL DEFAULT '[]',
            trace_tail TEXT NOT NULL DEFAULT '',
            screenshot_key TEXT NOT NULL DEFAULT '',
            auto_diagnosis TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'OPEN',
            created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_tickets_user ON tickets(user_id, created_at DESC)",
        """
        CREATE TABLE IF NOT EXISTS learned_fixes (
            pattern_id TEXT PRIMARY KEY,
            source_type TEXT NOT NULL,
            error_signature TEXT NOT NULL,
            ast_pattern TEXT NOT NULL,
            root_cause TEXT NOT NULL,
            verified_diff TEXT NOT NULL,
            approved_count INTEGER NOT NULL DEFAULT 1,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
            search_vec TSVECTOR GENERATED ALWAYS AS (
                to_tsvector(
                    'english',
                    coalesce(error_signature, '') || ' ' || coalesce(ast_pattern, '') || ' ' || coalesce(root_cause, '')
                )
            ) STORED
        )
        """,
        "CREATE INDEX IF NOT EXISTS idx_learned_fixes_search ON learned_fixes USING GIN (search_vec)",
    ]
    with conn.cursor() as cur:
        for stmt in statements:
            cur.execute(stmt)
    conn.commit()


def ensure_schema(*, custom_dir: str | Path | None = None) -> str:
    """Ensure Day 1 tables exist on active backend (Postgres or SQLite fallback)."""
    global _PG_MIGRATED
    if custom_dir is None and db_backend_mode() == "postgres":
        pool = _get_pg_pool()
        with pool.connection() as conn:
            if not _PG_MIGRATED:
                _migrate_pg(conn)
                _PG_MIGRATED = True
        return "postgres"
    db_path = _sqlite_db_path(custom_dir)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    try:
        _init_sqlite_conn(conn)
    finally:
        conn.close()
    return "sqlite"


@contextmanager
def _db_conn(*, custom_dir: str | Path | None = None) -> Iterator[tuple[str, Any]]:
    """Yield ('postgres'|'sqlite', connection) with schema initialized."""
    global _PG_MIGRATED
    if custom_dir is None and db_backend_mode() == "postgres":
        pool = _get_pg_pool()
        with pool.connection() as conn:
            if not _PG_MIGRATED:
                with _INIT_LOCK:
                    if not _PG_MIGRATED:
                        _migrate_pg(conn)
                        _PG_MIGRATED = True
            yield "postgres", conn
        return

    db_path = _sqlite_db_path(custom_dir)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    try:
        _init_sqlite_conn(conn)
        yield "sqlite", conn
    finally:
        conn.close()


def _q(mode: str, sql: str) -> str:
    """Convert ? placeholders to %s when targeting psycopg Postgres."""
    return sql.replace("?", "%s") if mode == "postgres" else sql


def _iso(val: Any) -> str:
    if isinstance(val, datetime):
        return val.isoformat()
    return str(val or "")


def ensure_org(org_id: str, *, custom_dir: str | Path | None = None) -> None:
    if not org_id:
        return
    now = _utc_now()
    with _db_conn(custom_dir=custom_dir) as (mode, conn):
        sql = (
            "INSERT INTO orgs (org_id, plan_tier, credits_remaining, created_at) VALUES (%s, 'free', 10, %s) ON CONFLICT (org_id) DO NOTHING"
            if mode == "postgres"
            else "INSERT OR IGNORE INTO orgs (org_id, plan_tier, credits_remaining, created_at) VALUES (?, 'free', 10, ?)"
        )
        conn.execute(sql, (org_id, now))
        conn.commit()


def save_checkpoint(
    thread_id: str,
    user_id: str,
    status: str,
    state: dict[str, Any],
    *,
    custom_dir: str | Path | None = None,
) -> None:
    now = _utc_now()
    state_json = json.dumps(state, default=str)
    with _db_conn(custom_dir=custom_dir) as (mode, conn):
        sql = (
            """
            INSERT INTO run_checkpoints (thread_id, user_id, status, state_json, updated_at)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (thread_id) DO UPDATE SET
                user_id = EXCLUDED.user_id,
                status = EXCLUDED.status,
                state_json = EXCLUDED.state_json,
                updated_at = EXCLUDED.updated_at
            """
            if mode == "postgres"
            else """
            INSERT OR REPLACE INTO run_checkpoints (thread_id, user_id, status, state_json, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """
        )
        conn.execute(sql, (thread_id, user_id, status, state_json, now))
        conn.commit()


def load_checkpoint(thread_id: str, *, custom_dir: str | Path | None = None) -> dict[str, Any] | None:
    with _db_conn(custom_dir=custom_dir) as (mode, conn):
        row = conn.execute(
            _q(mode, "SELECT thread_id, user_id, status, state_json, updated_at FROM run_checkpoints WHERE thread_id = ?"),
            (thread_id,),
        ).fetchone()
    if not row:
        return None
    item = dict(row)
    try:
        item["state"] = json.loads(item.get("state_json") or "{}")
    except json.JSONDecodeError:
        item["state"] = {}
    item["updated_at"] = _iso(item.get("updated_at"))
    return item


def delete_checkpoint(thread_id: str, *, custom_dir: str | Path | None = None) -> None:
    with _db_conn(custom_dir=custom_dir) as (mode, conn):
        conn.execute(_q(mode, "DELETE FROM run_checkpoints WHERE thread_id = ?"), (thread_id,))
        conn.commit()


def upsert_debug_session_row(
    *,
    debug_id: str,
    user_id: str,
    thread_id: str,
    scenario_id: str,
    original_code: str,
    original_tests: str = "",
    status: str = "RUNNING",
    custom_dir: str | Path | None = None,
) -> None:
    ensure_org(user_id, custom_dir=custom_dir)
    now = _utc_now()
    orig_json = json.dumps({"code": original_code, "tests": original_tests})
    with _db_conn(custom_dir=custom_dir) as (mode, conn):
        sql = (
            """
            INSERT INTO debug_sessions (
                debug_id, user_id, thread_id, scenario_id, original_files_json,
                healed_files_json, unified_diff, status, test_integrity, confidence_score,
                artifact_zip_key, created_at, updated_at
            ) VALUES (%s, %s, %s, %s, %s, '{}', '', %s, '', NULL, '', %s, %s)
            ON CONFLICT (debug_id) DO UPDATE SET
                status = EXCLUDED.status,
                updated_at = EXCLUDED.updated_at
            """
            if mode == "postgres"
            else """
            INSERT OR REPLACE INTO debug_sessions (
                debug_id, user_id, thread_id, scenario_id, original_files_json,
                healed_files_json, unified_diff, status, test_integrity, confidence_score,
                artifact_zip_key, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, '{}', '', ?, '', NULL, '', ?, ?)
            """
        )
        conn.execute(sql, (debug_id, user_id, thread_id, scenario_id, orig_json, status, now, now))
        conn.commit()


def update_debug_session_row(
    user_id: str,
    debug_id: str,
    *,
    healed_code: str | None = None,
    healed_files: dict[str, str] | None = None,
    unified_diff: str | None = None,
    status: str | None = None,
    test_integrity: str | None = None,
    confidence_score: int | None = None,
    artifact_zip_key: str | None = None,
    custom_dir: str | Path | None = None,
) -> None:
    fields = ["updated_at = ?"]
    vals: list[Any] = [_utc_now()]
    if healed_files is not None:
        fields.append("healed_files_json = ?")
        vals.append(json.dumps(healed_files))
    elif healed_code is not None:
        fields.append("healed_files_json = ?")
        vals.append(json.dumps({"code": healed_code}))
    if unified_diff is not None:
        fields.append("unified_diff = ?")
        vals.append(unified_diff)
    if status is not None:
        fields.append("status = ?")
        vals.append(status)
    if test_integrity is not None:
        fields.append("test_integrity = ?")
        vals.append(test_integrity)
    if confidence_score is not None:
        fields.append("confidence_score = ?")
        vals.append(int(confidence_score))
    if artifact_zip_key is not None:
        fields.append("artifact_zip_key = ?")
        vals.append(artifact_zip_key)
    vals.extend([debug_id, user_id])
    with _db_conn(custom_dir=custom_dir) as (mode, conn):
        conn.execute(
            _q(mode, f"UPDATE debug_sessions SET {', '.join(fields)} WHERE debug_id = ? AND user_id = ?"),
            vals,
        )
        conn.commit()


def save_research_report_row(
    *,
    research_id: str,
    debug_id: str,
    user_id: str,
    failure_category: str,
    root_cause_summary: str,
    ast_symbols: dict[str, Any] | list[Any],
    recalled_patterns: list[Any],
    edge_case_risks: list[str],
    recommended_strategy: str,
    custom_dir: str | Path | None = None,
) -> None:
    now = _utc_now()
    with _db_conn(custom_dir=custom_dir) as (mode, conn):
        sql = (
            """
            INSERT INTO deep_research_reports (
                research_id, debug_id, user_id, failure_category, root_cause_summary,
                ast_symbols_json, recalled_patterns_json, edge_case_risks_json,
                recommended_strategy, created_at
            ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (research_id) DO UPDATE SET
                root_cause_summary = EXCLUDED.root_cause_summary,
                recommended_strategy = EXCLUDED.recommended_strategy
            """
            if mode == "postgres"
            else """
            INSERT OR REPLACE INTO deep_research_reports (
                research_id, debug_id, user_id, failure_category, root_cause_summary,
                ast_symbols_json, recalled_patterns_json, edge_case_risks_json,
                recommended_strategy, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """
        )
        conn.execute(
            sql,
            (
                research_id,
                debug_id,
                user_id,
                failure_category,
                root_cause_summary,
                json.dumps(ast_symbols),
                json.dumps(recalled_patterns),
                json.dumps(edge_case_risks),
                recommended_strategy,
                now,
            ),
        )
        conn.commit()


def _parse_json(raw: Any, default: Any) -> Any:
    if isinstance(raw, (dict, list)):
        return raw
    try:
        return json.loads(raw) if raw else default
    except Exception:
        return default


def list_debug_sessions_rows(
    user_id: str,
    *,
    limit: int = 25,
    custom_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    with _db_conn(custom_dir=custom_dir) as (mode, conn):
        rows = conn.execute(
            _q(
                mode,
                """
                SELECT
                    d.debug_id, d.thread_id, d.scenario_id, d.status,
                    d.test_integrity, d.confidence_score, d.artifact_zip_key,
                    d.created_at, d.updated_at,
                    r.research_id, r.failure_category, r.root_cause_summary
                FROM debug_sessions d
                LEFT JOIN deep_research_reports r
                    ON r.debug_id = d.debug_id AND r.user_id = d.user_id
                WHERE d.user_id = ?
                ORDER BY d.updated_at DESC
                LIMIT ?
                """,
            ),
            (user_id, limit),
        ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        item["created_at"] = _iso(item.get("created_at"))
        item["updated_at"] = _iso(item.get("updated_at"))
        item["research_id"] = item.get("research_id") or ""
        item["failure_category"] = item.get("failure_category") or ""
        item["root_cause_summary"] = item.get("root_cause_summary") or ""
        out.append(item)
    return out


def get_debug_session_detail_row(
    user_id: str,
    debug_id: str,
    *,
    custom_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    with _db_conn(custom_dir=custom_dir) as (mode, conn):
        row = conn.execute(
            _q(mode, "SELECT * FROM debug_sessions WHERE debug_id = ? AND user_id = ?"),
            (debug_id, user_id),
        ).fetchone()
        if not row:
            return None
        res_row = conn.execute(
            _q(
                mode,
                "SELECT * FROM deep_research_reports WHERE debug_id = ? AND user_id = ? ORDER BY created_at DESC LIMIT 1",
            ),
            (debug_id, user_id),
        ).fetchone()

    s = dict(row)
    orig = _parse_json(s.get("original_files_json"), {})
    healed = _parse_json(s.get("healed_files_json"), {})
    healed_code = healed.get("code") if isinstance(healed, dict) and "code" in healed else (
        "\n\n".join(f"# === {k} ===\n{v}" for k, v in sorted(healed.items())) if isinstance(healed, dict) else ""
    )
    research_dict: dict[str, Any] | None = None
    if res_row:
        r = dict(res_row)
        research_dict = {
            "research_id": r["research_id"],
            "debug_id": r["debug_id"],
            "failure_category": r["failure_category"],
            "root_cause_summary": r["root_cause_summary"],
            "ast_symbols": _parse_json(r.get("ast_symbols_json"), {}),
            "recalled_patterns": _parse_json(r.get("recalled_patterns_json"), []),
            "edge_case_risks": _parse_json(r.get("edge_case_risks_json"), []),
            "recommended_strategy": r["recommended_strategy"],
            "created_at": _iso(r.get("created_at")),
        }

    return {
        "debug_id": s["debug_id"],
        "user_id": s["user_id"],
        "thread_id": s["thread_id"],
        "scenario_id": s["scenario_id"],
        "original_code": orig.get("code", "") if isinstance(orig, dict) else "",
        "original_tests": orig.get("tests", "") if isinstance(orig, dict) else "",
        "healed_code": healed_code or "",
        "healed_files": healed if isinstance(healed, dict) else {},
        "unified_diff": s.get("unified_diff") or "",
        "status": s.get("status") or "",
        "test_integrity": s.get("test_integrity") or "",
        "confidence_score": s.get("confidence_score"),
        "artifact_zip_key": s.get("artifact_zip_key") or "",
        "created_at": _iso(s.get("created_at")),
        "updated_at": _iso(s.get("updated_at")),
        "research_id": research_dict["research_id"] if research_dict else "",
        "research_report": research_dict,
    }


def delete_debug_session_row(
    user_id: str,
    debug_id: str,
    *,
    custom_dir: str | Path | None = None,
) -> bool:
    with _db_conn(custom_dir=custom_dir) as (mode, conn):
        conn.execute(
            _q(mode, "DELETE FROM deep_research_reports WHERE debug_id = ? AND user_id = ?"),
            (debug_id, user_id),
        )
        cur = conn.execute(
            _q(mode, "DELETE FROM debug_sessions WHERE debug_id = ? AND user_id = ?"),
            (debug_id, user_id),
        )
        conn.commit()
        return bool(cur.rowcount and cur.rowcount > 0)


def clear_debug_sessions_for_user(
    user_id: str,
    *,
    custom_dir: str | Path | None = None,
) -> int:
    with _db_conn(custom_dir=custom_dir) as (mode, conn):
        conn.execute(_q(mode, "DELETE FROM deep_research_reports WHERE user_id = ?"), (user_id,))
        cur = conn.execute(_q(mode, "DELETE FROM debug_sessions WHERE user_id = ?"), (user_id,))
        conn.commit()
        return int(cur.rowcount or 0)


def insert_ticket_row(
    *,
    ticket_id: str,
    user_id: str,
    category: str,
    demo_worked: str,
    has_pytest_asserts: str,
    description: str,
    thread_id: str,
    failed_stage: str,
    running_files: list[str],
    trace_tail: str,
    screenshot_key: str,
    auto_diagnosis: str,
    status: str,
    created_at: str,
    custom_dir: str | Path | None = None,
) -> None:
    ensure_org(user_id, custom_dir=custom_dir)
    with _db_conn(custom_dir=custom_dir) as (mode, conn):
        conn.execute(
            _q(
                mode,
                """
                INSERT INTO tickets (
                    ticket_id, user_id, category, demo_worked, has_pytest_asserts,
                    description, thread_id, failed_stage, running_files_json,
                    trace_tail, screenshot_key, auto_diagnosis, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
            ),
            (
                ticket_id,
                user_id,
                category,
                demo_worked,
                has_pytest_asserts,
                description,
                thread_id,
                failed_stage,
                json.dumps(running_files),
                trace_tail,
                screenshot_key,
                auto_diagnosis,
                status,
                created_at,
            ),
        )
        conn.commit()


def list_ticket_rows(
    user_id: str | None = None,
    *,
    status_filter: str | None = None,
    limit: int = 100,
    custom_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    clauses: list[str] = []
    params: list[Any] = []
    if user_id is not None:
        clauses.append("user_id = ?")
        params.append(user_id)
    if status_filter and status_filter in ("OPEN", "AUTO-TRIAGED", "RESOLVED"):
        clauses.append("status = ?")
        params.append(status_filter)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    params.append(limit)
    with _db_conn(custom_dir=custom_dir) as (mode, conn):
        rows = conn.execute(
            _q(mode, f"SELECT * FROM tickets {where} ORDER BY created_at DESC LIMIT ?"),
            params,
        ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["created_at"] = _iso(item.get("created_at"))
        out.append(item)
    return out


def get_ticket_row(
    ticket_id: str,
    *,
    user_id: str | None = None,
    custom_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    with _db_conn(custom_dir=custom_dir) as (mode, conn):
        if user_id is not None:
            row = conn.execute(
                _q(mode, "SELECT * FROM tickets WHERE ticket_id = ? AND user_id = ?"),
                (ticket_id, user_id),
            ).fetchone()
        else:
            row = conn.execute(
                _q(mode, "SELECT * FROM tickets WHERE ticket_id = ?"),
                (ticket_id,),
            ).fetchone()
    if not row:
        return None
    item = dict(row)
    item["created_at"] = _iso(item.get("created_at"))
    return item


def update_ticket_status_row(
    ticket_id: str,
    status: str,
    *,
    user_id: str | None = None,
    custom_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    with _db_conn(custom_dir=custom_dir) as (mode, conn):
        if user_id is not None:
            conn.execute(
                _q(mode, "UPDATE tickets SET status = ? WHERE ticket_id = ? AND user_id = ?"),
                (status, ticket_id, user_id),
            )
        else:
            conn.execute(
                _q(mode, "UPDATE tickets SET status = ? WHERE ticket_id = ?"),
                (status, ticket_id),
            )
        conn.commit()
    return get_ticket_row(ticket_id, user_id=user_id, custom_dir=custom_dir)


def upsert_learned_fix_row(
    *,
    pattern_id: str | None = None,
    source_type: str,
    error_signature: str,
    ast_pattern: str,
    root_cause: str,
    verified_diff: str,
    custom_dir: str | Path | None = None,
) -> str:
    sig = (error_signature or "UnknownError").strip()[:240]
    ast_p = (ast_pattern or "").strip()[:320]
    cause = (root_cause or "").strip()[:800]
    diff = (verified_diff or "").strip()[:4000]
    dedupe = hashlib.sha256(f"{sig}|{ast_p}".encode("utf-8")).hexdigest()[:12]
    pid = pattern_id or f"pat_{dedupe}"
    now = _utc_now()

    with _db_conn(custom_dir=custom_dir) as (mode, conn):
        if mode == "postgres":
            conn.execute(
                """
                INSERT INTO learned_fixes (
                    pattern_id, source_type, error_signature, ast_pattern,
                    root_cause, verified_diff, approved_count, updated_at
                ) VALUES (%s, %s, %s, %s, %s, %s, 1, %s)
                ON CONFLICT (pattern_id) DO UPDATE SET
                    root_cause = EXCLUDED.root_cause,
                    verified_diff = EXCLUDED.verified_diff,
                    approved_count = learned_fixes.approved_count + 1,
                    updated_at = EXCLUDED.updated_at
                """,
                (pid, source_type[:40], sig, ast_p, cause, diff, now),
            )
        else:
            existing = conn.execute(
                "SELECT approved_count FROM learned_fixes WHERE pattern_id = ?", (pid,)
            ).fetchone()
            cnt = int(existing["approved_count"]) + 1 if existing else 1
            conn.execute(
                """
                INSERT OR REPLACE INTO learned_fixes (
                    pattern_id, source_type, error_signature, ast_pattern,
                    root_cause, verified_diff, approved_count, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (pid, source_type[:40], sig, ast_p, cause, diff, cnt, now),
            )
            conn.execute("DELETE FROM learned_fixes_fts_v2 WHERE pattern_id = ?", (pid,))
            conn.execute(
                """
                INSERT INTO learned_fixes_fts_v2 (
                    pattern_id, source_type, error_signature, ast_pattern, root_cause, verified_diff, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (pid, source_type[:40], sig, ast_p, cause, diff, now),
            )
        conn.commit()
    return pid


def search_learned_fixes_rows(
    query_text: str,
    *,
    limit: int = 3,
    custom_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    cleaned = " ".join(re.findall(r"[A-Za-z0-9_]{2,}", query_text or ""))[:200]
    if not cleaned:
        return []
    with _db_conn(custom_dir=custom_dir) as (mode, conn):
        if mode == "postgres":
            rows = conn.execute(
                """
                SELECT pattern_id, source_type, error_signature, ast_pattern,
                       root_cause, verified_diff, approved_count, updated_at
                FROM learned_fixes
                WHERE search_vec @@ plainto_tsquery('english', %s)
                ORDER BY ts_rank(search_vec, plainto_tsquery('english', %s)) DESC, approved_count DESC
                LIMIT %s
                """,
                (cleaned, cleaned, limit),
            ).fetchall()
        else:
            fts_q = " OR ".join(f'"{t}"' for t in cleaned.split()[:8])
            try:
                rows = conn.execute(
                    """
                    SELECT l.pattern_id, l.source_type, l.error_signature, l.ast_pattern,
                           l.root_cause, l.verified_diff, l.approved_count, l.updated_at
                    FROM learned_fixes_fts_v2 f
                    JOIN learned_fixes l ON l.pattern_id = f.pattern_id
                    WHERE learned_fixes_fts_v2 MATCH ?
                    ORDER BY bm25(learned_fixes_fts_v2)
                    LIMIT ?
                    """,
                    (fts_q, limit),
                ).fetchall()
            except sqlite3.Error:
                rows = []
    out: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["updated_at"] = _iso(item.get("updated_at"))
        out.append(item)
    return out
