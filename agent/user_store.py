import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.db import (
    clear_debug_sessions_for_user,
    delete_debug_session_row,
    get_debug_session_detail_row,
    list_debug_sessions_rows,
    save_research_report_row,
    update_debug_session_row,
    upsert_debug_session_row,
)
from agent.storage import get_data_dir

USER_ID_RE = re.compile(r"^usr_[a-f0-9]{16}$")
DEBUG_ID_RE = re.compile(r"^dbg_[a-f0-9]{12}$")
RESEARCH_ID_RE = re.compile(r"^res_[a-f0-9]{12}$")

_DB_LOCK = threading.Lock()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _users_dir(data_dir: str | Path | None = None) -> Path:
    base = get_data_dir(data_dir)
    users = (base / "users").resolve()
    if not users.is_relative_to(base):
        raise ValueError("Invalid AEGIS_DATA_DIR configuration.")
    return users


def is_valid_user_id(user_id: str | None) -> bool:
    """Return True iff user_id strictly matches ^usr_[a-f0-9]{16}$."""
    return bool(user_id and USER_ID_RE.fullmatch(user_id.strip()))


def ensure_user_id(raw_user_id: str | None = None) -> str:
    """Validate an incoming user_id or generate a fresh usr_<16hex> tenant ID."""
    if raw_user_id:
        cleaned = raw_user_id.strip()
        if USER_ID_RE.fullmatch(cleaned):
            return cleaned
    return f"usr_{secrets.token_hex(8)}"


def generate_debug_id() -> str:
    """Generate a unique dbg_<12hex> debug session identifier."""
    return f"dbg_{secrets.token_hex(6)}"


def generate_research_id() -> str:
    """Generate a unique res_<12hex> deep research dossier identifier."""
    return f"res_{secrets.token_hex(6)}"


def user_id_for_google_sub(sub: str) -> str:
    """Map a verified Google OAuth `sub` deterministically to a usr_<16hex> tenant ID."""
    cleaned = (sub or "").strip()
    if not cleaned:
        raise ValueError("Google subject identifier cannot be empty.")
    digest = hashlib.sha256(f"google:{cleaned}".encode("utf-8")).hexdigest()[:16]
    return f"usr_{digest}"


def user_id_for_github_id(github_id: str | int) -> str:
    """Map a verified GitHub user ID deterministically to a usr_<16hex> tenant ID."""
    cleaned = str(github_id).strip()
    if not cleaned:
        raise ValueError("GitHub identifier cannot be empty.")
    digest = hashlib.sha256(f"github:{cleaned}".encode("utf-8")).hexdigest()[:16]
    return f"usr_{digest}"


def user_id_for_email(email: str) -> str:
    """Map a normalized email address deterministically to a usr_<16hex> tenant ID."""
    cleaned = (email or "").strip().lower()
    if not cleaned:
        raise ValueError("Email cannot be empty.")
    digest = hashlib.sha256(f"email:{cleaned}".encode("utf-8")).hexdigest()[:16]
    return f"usr_{digest}"


def _resolve_user_db_path(
    user_id: str,
    *,
    data_dir: str | Path | None = None,
    create_dir: bool = True,
) -> Path:
    cleaned = (user_id or "").strip()
    if not USER_ID_RE.fullmatch(cleaned):
        raise ValueError("Invalid user_id format.")
    users_dir = _users_dir(data_dir)
    if create_dir:
        users_dir.mkdir(parents=True, exist_ok=True)
    db_path = (users_dir / f"{cleaned}.db").resolve()
    if not db_path.is_relative_to(users_dir):
        raise ValueError("Path traversal blocked for user_id.")
    return db_path


def _connect(user_id: str, data_dir: str | Path | None = None) -> sqlite3.Connection:
    db_path = _resolve_user_db_path(user_id, data_dir=data_dir, create_dir=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS debug_sessions (
            debug_id TEXT PRIMARY KEY,
            thread_id TEXT,
            scenario_id TEXT,
            original_code TEXT,
            original_tests TEXT,
            healed_code TEXT,
            unified_diff TEXT,
            status TEXT,
            test_integrity TEXT,
            confidence_score INTEGER,
            created_at TEXT,
            updated_at TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS deep_research_reports (
            research_id TEXT PRIMARY KEY,
            debug_id TEXT,
            failure_category TEXT,
            root_cause_summary TEXT,
            ast_symbols_json TEXT,
            recalled_patterns_json TEXT,
            edge_case_risks_json TEXT,
            recommended_strategy TEXT,
            created_at TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS user_profiles (
            user_id TEXT PRIMARY KEY,
            auth_provider TEXT,
            email TEXT,
            name TEXT,
            picture TEXT,
            updated_at TEXT
        )
        """
    )
    conn.commit()
    return conn


def create_debug_session(
    user_id: str,
    *,
    thread_id: str,
    scenario_id: str,
    original_code: str,
    original_tests: str = "",
    status: str = "RUNNING",
    debug_id: str | None = None,
    data_dir: str | Path | None = None,
) -> str:
    """Persist initial code snapshot and debug_id inside the user's isolated SQLite DB."""
    resolved_user = ensure_user_id(user_id)
    if debug_id and DEBUG_ID_RE.fullmatch(debug_id):
        resolved_debug_id = debug_id
    else:
        resolved_debug_id = generate_debug_id()
    now = _utc_now()

    with _DB_LOCK:
        upsert_debug_session_row(
            debug_id=resolved_debug_id,
            user_id=resolved_user,
            thread_id=thread_id,
            scenario_id=scenario_id,
            original_code=original_code,
            original_tests=original_tests,
            status=status,
            custom_dir=data_dir,
        )
        conn = _connect(resolved_user, data_dir=data_dir)
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO debug_sessions (
                    debug_id, thread_id, scenario_id, original_code, original_tests,
                    healed_code, unified_diff, status, test_integrity, confidence_score,
                    created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resolved_debug_id,
                    thread_id,
                    scenario_id,
                    original_code,
                    original_tests,
                    "",
                    "",
                    status,
                    "",
                    None,
                    now,
                    now,
                ),
            )
            conn.commit()
        finally:
            conn.close()
    return resolved_debug_id


def save_deep_research(
    user_id: str,
    *,
    debug_id: str,
    failure_category: str,
    root_cause_summary: str,
    ast_symbols: dict[str, Any] | list[Any],
    recalled_patterns: list[Any],
    edge_case_risks: list[str],
    recommended_strategy: str,
    research_id: str | None = None,
    data_dir: str | Path | None = None,
) -> str:
    """Persist a structured Deep Research dossier linked to debug_id."""
    resolved_user = ensure_user_id(user_id)
    if research_id and RESEARCH_ID_RE.fullmatch(research_id):
        resolved_research_id = research_id
    else:
        resolved_research_id = generate_research_id()
    now = _utc_now()

    with _DB_LOCK:
        save_research_report_row(
            research_id=resolved_research_id,
            debug_id=debug_id,
            user_id=resolved_user,
            failure_category=failure_category,
            root_cause_summary=root_cause_summary,
            ast_symbols=ast_symbols,
            recalled_patterns=recalled_patterns,
            edge_case_risks=edge_case_risks,
            recommended_strategy=recommended_strategy,
            custom_dir=data_dir,
        )
        conn = _connect(resolved_user, data_dir=data_dir)
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO deep_research_reports (
                    research_id, debug_id, failure_category, root_cause_summary,
                    ast_symbols_json, recalled_patterns_json, edge_case_risks_json,
                    recommended_strategy, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    resolved_research_id,
                    debug_id,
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
        finally:
            conn.close()
    return resolved_research_id


def update_debug_result(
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
    data_dir: str | Path | None = None,
) -> None:
    """Update a debug_sessions row with intermediate or terminal results."""
    if not is_valid_user_id(user_id) or not (debug_id and DEBUG_ID_RE.fullmatch(debug_id)):
        return

    update_debug_session_row(
        user_id.strip(),
        debug_id,
        healed_code=healed_code,
        healed_files=healed_files,
        unified_diff=unified_diff,
        status=status,
        test_integrity=test_integrity,
        confidence_score=confidence_score,
        artifact_zip_key=artifact_zip_key,
        custom_dir=data_dir,
    )

    fields: list[str] = ["updated_at = ?"]
    values: list[Any] = [_utc_now()]
    if healed_code is not None:
        fields.append("healed_code = ?")
        values.append(healed_code)
    if unified_diff is not None:
        fields.append("unified_diff = ?")
        values.append(unified_diff)
    if status is not None:
        fields.append("status = ?")
        values.append(status)
    if test_integrity is not None:
        fields.append("test_integrity = ?")
        values.append(test_integrity)
    if confidence_score is not None:
        fields.append("confidence_score = ?")
        values.append(int(confidence_score))
    values.append(debug_id)

    with _DB_LOCK:
        conn = _connect(user_id.strip(), data_dir=data_dir)
        try:
            conn.execute(
                f"UPDATE debug_sessions SET {', '.join(fields)} WHERE debug_id = ?",
                values,
            )
            conn.commit()
        finally:
            conn.close()


def save_user_profile(
    user_id: str,
    *,
    auth_provider: str,
    email: str = "",
    name: str = "",
    picture: str = "",
    data_dir: str | Path | None = None,
) -> None:
    """Persist authenticated identity metadata inside the user's isolated DB."""
    resolved_user = ensure_user_id(user_id)
    now = _utc_now()
    with _DB_LOCK:
        conn = _connect(resolved_user, data_dir=data_dir)
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO user_profiles (
                    user_id, auth_provider, email, name, picture, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (resolved_user, auth_provider, email, name, picture, now),
            )
            conn.commit()
        finally:
            conn.close()


def get_user_profile(
    user_id: str,
    *,
    data_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Read stored profile metadata for user_id without creating a new DB file."""
    if not is_valid_user_id(user_id):
        return None
    db_path = _resolve_user_db_path(user_id, data_dir=data_dir, create_dir=False)
    if not db_path.is_file():
        return None
    with _DB_LOCK:
        conn = _connect(user_id.strip(), data_dir=data_dir)
        try:
            row = conn.execute(
                "SELECT * FROM user_profiles WHERE user_id = ?",
                (user_id.strip(),),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()


def delete_debug_session(
    user_id: str,
    debug_id: str,
    *,
    data_dir: str | Path | None = None,
) -> bool:
    """Delete one debug session and linked deep research dossier strictly for user_id."""
    if not is_valid_user_id(user_id):
        return False
    cleaned_debug = (debug_id or "").strip()
    if not DEBUG_ID_RE.fullmatch(cleaned_debug):
        return False
    db_path = _resolve_user_db_path(user_id, data_dir=data_dir, create_dir=False)
    with _DB_LOCK:
        deleted_v2 = delete_debug_session_row(user_id.strip(), cleaned_debug, custom_dir=data_dir)
        deleted_local = False
        if db_path.is_file():
            conn = _connect(user_id.strip(), data_dir=data_dir)
            try:
                conn.execute(
                    "DELETE FROM deep_research_reports WHERE debug_id = ?",
                    (cleaned_debug,),
                )
                cur = conn.execute(
                    "DELETE FROM debug_sessions WHERE debug_id = ?",
                    (cleaned_debug,),
                )
                conn.commit()
                deleted_local = cur.rowcount > 0
            finally:
                conn.close()
        return deleted_v2 or deleted_local


def clear_user_history(
    user_id: str,
    *,
    data_dir: str | Path | None = None,
) -> int:
    """Delete all debug sessions and research reports strictly inside user_id's DB."""
    if not is_valid_user_id(user_id):
        return 0
    db_path = _resolve_user_db_path(user_id, data_dir=data_dir, create_dir=False)
    with _DB_LOCK:
        cleared_v2 = clear_debug_sessions_for_user(user_id.strip(), custom_dir=data_dir)
        cleared_local = 0
        if db_path.is_file():
            conn = _connect(user_id.strip(), data_dir=data_dir)
            try:
                conn.execute("DELETE FROM deep_research_reports")
                cur = conn.execute("DELETE FROM debug_sessions")
                conn.commit()
                cleared_local = int(cur.rowcount or 0)
            finally:
                conn.close()
        return max(cleared_v2, cleared_local)


def _connect_accounts(data_dir: str | Path | None = None) -> sqlite3.Connection:
    base = get_data_dir(data_dir)
    base.mkdir(parents=True, exist_ok=True)
    db_path = (base / "auth_accounts.db").resolve()
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS email_accounts (
            email TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def _hash_password(password: str, salt: bytes | None = None) -> str:
    salt_bytes = salt or secrets.token_bytes(16)
    dk = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt_bytes,
        n=16384,
        r=8,
        p=1,
        dklen=32,
    )
    return f"scrypt${salt_bytes.hex()}${dk.hex()}"


def _verify_password(password: str, stored_hash: str) -> bool:
    parts = (stored_hash or "").split("$")
    if len(parts) != 3 or parts[0] != "scrypt":
        return False
    try:
        salt_bytes = bytes.fromhex(parts[1])
        expected = bytes.fromhex(parts[2])
    except ValueError:
        return False
    candidate = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt_bytes,
        n=16384,
        r=8,
        p=1,
        dklen=len(expected),
    )
    return hmac.compare_digest(candidate, expected)


def create_email_account(
    *,
    email: str,
    password: str,
    name: str = "",
    data_dir: str | Path | None = None,
) -> dict[str, str]:
    """Create a salted scrypt account mapped deterministically to its isolated tenant DB."""
    norm_email = (email or "").strip().lower()
    display_name = (name or "").strip() or norm_email.split("@", 1)[0]
    user_id = user_id_for_email(norm_email)
    pw_hash = _hash_password(password)
    now = _utc_now()

    with _DB_LOCK:
        conn = _connect_accounts(data_dir=data_dir)
        try:
            existing = conn.execute(
                "SELECT email FROM email_accounts WHERE email = ?",
                (norm_email,),
            ).fetchone()
            if existing:
                raise ValueError("An account with this email already exists. Please sign in.")
            conn.execute(
                """
                INSERT INTO email_accounts (email, user_id, name, password_hash, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (norm_email, user_id, display_name, pw_hash, now, now),
            )
            conn.commit()
        finally:
            conn.close()

    save_user_profile(
        user_id,
        auth_provider="email",
        email=norm_email,
        name=display_name,
        picture="",
        data_dir=data_dir,
    )
    return {
        "user_id": user_id,
        "provider": "email",
        "email": norm_email,
        "name": display_name,
        "picture": "",
    }


def authenticate_email_account(
    *,
    email: str,
    password: str,
    data_dir: str | Path | None = None,
) -> dict[str, str] | None:
    """Verify email/password via constant-time scrypt check and return user identity dict."""
    norm_email = (email or "").strip().lower()
    if not norm_email or not password:
        return None
    with _DB_LOCK:
        conn = _connect_accounts(data_dir=data_dir)
        try:
            row = conn.execute(
                "SELECT email, user_id, name, password_hash FROM email_accounts WHERE email = ?",
                (norm_email,),
            ).fetchone()
        finally:
            conn.close()
    if not row or not _verify_password(password, row["password_hash"]):
        return None
    return {
        "user_id": str(row["user_id"]),
        "provider": "email",
        "email": str(row["email"]),
        "name": str(row["name"]),
        "picture": "",
    }


def list_user_sessions(
    user_id: str,
    limit: int = 25,
    *,
    data_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """List recent debug_id sessions strictly for user_id without creating new DB files."""
    if not is_valid_user_id(user_id):
        return []
    safe_limit = max(1, min(int(limit), 100))
    v2_rows = list_debug_sessions_rows(user_id.strip(), limit=safe_limit, custom_dir=data_dir)
    if v2_rows:
        return v2_rows
    db_path = _resolve_user_db_path(user_id, data_dir=data_dir, create_dir=False)
    if not db_path.is_file():
        return []
    with _DB_LOCK:
        conn = _connect(user_id.strip(), data_dir=data_dir)
        try:
            rows = conn.execute(
                """
                SELECT
                    d.debug_id,
                    d.thread_id,
                    d.scenario_id,
                    d.status,
                    d.test_integrity,
                    d.confidence_score,
                    d.created_at,
                    d.updated_at,
                    r.research_id,
                    r.failure_category,
                    r.root_cause_summary
                FROM debug_sessions d
                LEFT JOIN deep_research_reports r
                    ON r.research_id = (
                        SELECT r2.research_id
                        FROM deep_research_reports r2
                        WHERE r2.debug_id = d.debug_id
                        ORDER BY r2.rowid DESC
                        LIMIT 1
                    )
                ORDER BY d.updated_at DESC, d.rowid DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()


def _parse_json_safe(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return fallback


def get_debug_detail(
    user_id: str,
    debug_id: str,
    *,
    data_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return full session record and linked deep research dossier strictly for user_id."""
    if not is_valid_user_id(user_id):
        return None
    cleaned_debug = (debug_id or "").strip()
    if not DEBUG_ID_RE.fullmatch(cleaned_debug):
        return None
    detail = get_debug_session_detail_row(user_id.strip(), cleaned_debug, custom_dir=data_dir)
    if detail:
        return detail
    db_path = _resolve_user_db_path(user_id, data_dir=data_dir, create_dir=False)
    if not db_path.is_file():
        return None

    with _DB_LOCK:
        conn = _connect(user_id.strip(), data_dir=data_dir)
        try:
            sess_row = conn.execute(
                "SELECT * FROM debug_sessions WHERE debug_id = ?",
                (cleaned_debug,),
            ).fetchone()
            if not sess_row:
                return None

            res_row = conn.execute(
                """
                SELECT * FROM deep_research_reports
                WHERE debug_id = ?
                ORDER BY rowid DESC
                LIMIT 1
                """,
                (cleaned_debug,),
            ).fetchone()

            session_dict = dict(sess_row)
            research_dict: dict[str, Any] | None = None
            if res_row:
                raw_res = dict(res_row)
                research_dict = {
                    "research_id": raw_res["research_id"],
                    "debug_id": raw_res["debug_id"],
                    "failure_category": raw_res["failure_category"],
                    "root_cause_summary": raw_res["root_cause_summary"],
                    "ast_symbols": _parse_json_safe(raw_res.get("ast_symbols_json"), {}),
                    "recalled_patterns": _parse_json_safe(raw_res.get("recalled_patterns_json"), []),
                    "edge_case_risks": _parse_json_safe(raw_res.get("edge_case_risks_json"), []),
                    "recommended_strategy": raw_res["recommended_strategy"],
                    "created_at": raw_res["created_at"],
                }

            session_dict["research_id"] = research_dict["research_id"] if research_dict else ""
            session_dict["research_report"] = research_dict
            return session_dict
        finally:
            conn.close()


def recall_user_fixes(
    user_id: str,
    error_type: str,
    query_text: str,
    limit: int = 3,
    *,
    data_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Search the user's own healed sessions & research dossiers for similar past fixes."""
    if not is_valid_user_id(user_id):
        return []
    db_path = _resolve_user_db_path(user_id, data_dir=data_dir, create_dir=False)
    if not db_path.is_file():
        return []

    query_tokens = {
        tok
        for tok in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{2,}", f"{error_type} {query_text}".lower())
        if tok not in {"the", "and", "for", "with", "that", "from", "test", "error"}
    }

    with _DB_LOCK:
        conn = _connect(user_id.strip(), data_dir=data_dir)
        try:
            rows = conn.execute(
                """
                SELECT
                    d.debug_id,
                    d.scenario_id,
                    d.status,
                    d.confidence_score,
                    r.research_id,
                    r.failure_category,
                    r.root_cause_summary,
                    r.recommended_strategy
                FROM debug_sessions d
                LEFT JOIN deep_research_reports r ON r.debug_id = d.debug_id
                WHERE d.status IN ('HEALED', 'COMPLETED')
                ORDER BY d.updated_at DESC, d.rowid DESC
                LIMIT 50
                """
            ).fetchall()
        finally:
            conn.close()

    scored: list[tuple[int, dict[str, Any]]] = []
    for row in rows:
        item = dict(row)
        category = item.get("failure_category") or ""
        summary = item.get("root_cause_summary") or ""
        strategy = item.get("recommended_strategy") or ""
        score = 0
        if category and error_type and category.lower() == error_type.lower():
            score += 4
        row_tokens = set(
            re.findall(
                r"[a-zA-Z_][a-zA-Z0-9_]{2,}",
                f"{category} {summary} {strategy} {item.get('scenario_id', '')}".lower(),
            )
        )
        score += len(query_tokens & row_tokens)
        if score > 0:
            scored.append(
                (
                    score,
                    {
                        "source": "user_history",
                        "debug_id": item["debug_id"],
                        "research_id": item.get("research_id") or "",
                        "error_type": category or error_type,
                        "root_cause": summary,
                        "fix_pattern": strategy,
                    },
                )
            )
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [entry for _, entry in scored[:limit]]


def reconcile_stale_running_sessions(
    active_thread_ids: set[str] | None = None,
    *,
    max_age_seconds: int = 300,
    data_dir: str | Path | None = None,
) -> int:
    """Mark leftover RUNNING debug_sessions as INTERRUPTED when their worker is no longer active."""
    users_dir = _users_dir(data_dir)
    if not users_dir.is_dir():
        return 0
    active = active_thread_ids or set()
    now = datetime.now(timezone.utc)
    updated_total = 0

    for db_path in users_dir.glob("usr_*.db"):
        user_id = db_path.stem
        if not is_valid_user_id(user_id):
            continue
        with _DB_LOCK:
            conn = _connect(user_id, data_dir=data_dir)
            try:
                rows = conn.execute(
                    "SELECT debug_id, thread_id, updated_at FROM debug_sessions WHERE status = 'RUNNING'"
                ).fetchall()
                stale_ids: list[str] = []
                for row in rows:
                    if row["thread_id"] in active:
                        continue
                    if max_age_seconds <= 0:
                        stale_ids.append(row["debug_id"])
                        continue
                    try:
                        updated_dt = datetime.fromisoformat(row["updated_at"])
                        if (now - updated_dt).total_seconds() >= max_age_seconds:
                            stale_ids.append(row["debug_id"])
                    except Exception:
                        stale_ids.append(row["debug_id"])

                if stale_ids:
                    placeholders = ",".join("?" for _ in stale_ids)
                    now_iso = now.isoformat()
                    conn.execute(
                        f"UPDATE debug_sessions SET status = 'INTERRUPTED', updated_at = ? WHERE debug_id IN ({placeholders})",
                        [now_iso, *stale_ids],
                    )
                    conn.commit()
                    updated_total += len(stale_ids)
            finally:
                conn.close()
    return updated_total
