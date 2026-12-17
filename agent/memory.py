import os
import re
import sqlite3
from pathlib import Path
from typing import Any

from agent.storage import resolve_storage_path

DEFAULT_MEMORY_DB = resolve_storage_path("FIX_MEMORY_DB", "fix_memory.db")


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    resolved = (
        str(db_path)
        if db_path is not None
        else resolve_storage_path("FIX_MEMORY_DB", "fix_memory.db")
    )
    if resolved != ":memory:":
        Path(resolved).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(resolved, check_same_thread=False)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS learned_fixes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            error_type TEXT NOT NULL,
            root_cause TEXT NOT NULL,
            fix_pattern TEXT NOT NULL,
            target_file TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    conn.commit()
    return conn


def _keywords(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{2,}", text.lower())
        if tok not in {"the", "and", "for", "with", "that", "from", "test", "error"}
    }


def save_learned_fix(
    error_type: str,
    root_cause: str,
    fix_pattern: str,
    target_file: str,
    db_path: str | Path | None = None,
) -> int:
    """Persist an approved fix lesson into episodic SQLite memory."""
    conn = _connect(db_path)
    try:
        existing = conn.execute(
            """
            SELECT id FROM learned_fixes
            WHERE error_type = ? AND target_file = ? AND root_cause = ?
            """,
            (error_type, target_file, root_cause),
        ).fetchone()
        if existing:
            return int(existing[0])

        cur = conn.execute(
            """
            INSERT INTO learned_fixes (error_type, root_cause, fix_pattern, target_file)
            VALUES (?, ?, ?, ?)
            """,
            (error_type, root_cause, fix_pattern, target_file),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def recall_similar_fixes(
    error_type: str,
    query_text: str,
    limit: int = 3,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Recall past approved fixes matching error_type or keyword similarity."""
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT id, error_type, root_cause, fix_pattern, target_file, created_at
            FROM learned_fixes
            ORDER BY id DESC
            LIMIT 100
            """
        ).fetchall()
    finally:
        conn.close()

    query_tokens = _keywords(f"{error_type} {query_text}")
    scored: list[tuple[int, dict[str, Any]]] = []
    for row in rows:
        fix_id, row_err, root_cause, fix_pattern, target_file, created_at = row
        score = 0
        if row_err.lower() == error_type.lower() and error_type != "NONE":
            score += 5
        row_tokens = _keywords(f"{row_err} {root_cause} {fix_pattern} {target_file}")
        overlap = len(query_tokens & row_tokens)
        score += overlap
        if score > 0:
            scored.append(
                (
                    score,
                    {
                        "id": fix_id,
                        "error_type": row_err,
                        "root_cause": root_cause,
                        "fix_pattern": fix_pattern,
                        "target_file": target_file,
                        "created_at": created_at,
                        "score": score,
                    },
                )
            )

    scored.sort(key=lambda item: (-item[0], -item[1]["id"]))
    return [item[1] for item in scored[:limit]]


def list_learned_fixes(
    limit: int = 25,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return recent learned fixes for the dashboard memory bank."""
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT id, error_type, root_cause, fix_pattern, target_file, created_at
            FROM learned_fixes
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    finally:
        conn.close()

    return [
        {
            "id": row[0],
            "error_type": row[1],
            "root_cause": row[2],
            "fix_pattern": row[3],
            "target_file": row[4],
            "created_at": row[5],
        }
        for row in rows
    ]
