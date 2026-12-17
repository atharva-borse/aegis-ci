from __future__ import annotations

import json
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.self_upgrade import enqueue_ticket_pattern, upsert_learned_pattern
from agent.storage import resolve_data_subdir, resolve_storage_path

MAX_SCREENSHOT_BYTES = 2 * 1024 * 1024
ALLOWED_SCREENSHOT_EXTS = {".png", ".jpg", ".webp"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _tickets_db_path(db_path: str | Path | None = None) -> Path:
    if db_path is not None:
        p = Path(db_path).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    return Path(resolve_storage_path("AEGIS_TICKETS_DB", "tickets.db"))


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = _tickets_db_path(db_path)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=5000;")
    conn.execute(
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
            screenshot_path TEXT NOT NULL DEFAULT '',
            auto_diagnosis TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'OPEN',
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    return conn


def detect_screenshot_ext(filename: str | None, data: bytes) -> str:
    """Validate extension and magic bytes for .png, .jpg, or .webp screenshots."""
    ext = Path(filename or "").suffix.lower()
    if ext == ".jpeg":
        ext = ".jpg"
    if ext not in ALLOWED_SCREENSHOT_EXTS:
        raise ValueError("Screenshot must be .png, .jpg, or .webp.")
    if len(data) > MAX_SCREENSHOT_BYTES:
        raise ValueError("Screenshot exceeds 2 MB limit.")
    if ext == ".png" and not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Invalid PNG image bytes.")
    if ext == ".jpg" and not data.startswith(b"\xff\xd8\xff"):
        raise ValueError("Invalid JPG image bytes.")
    if ext == ".webp" and not (len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"):
        raise ValueError("Invalid WEBP image bytes.")
    return ext


def save_ticket_screenshot(
    ticket_id: str,
    filename: str | None,
    data: bytes,
    *,
    data_dir: str | Path | None = None,
) -> str:
    """Persist validated screenshot safely under AEGIS_DATA_DIR/ticket_uploads/."""
    ext = detect_screenshot_ext(filename, data)
    uploads_dir = resolve_data_subdir("ticket_uploads", custom_dir=data_dir)
    out_path = (uploads_dir / f"{ticket_id}{ext}").resolve()
    if not out_path.is_relative_to(uploads_dir):
        raise ValueError("Unsafe screenshot destination path.")
    out_path.write_bytes(data)
    return str(out_path)


def generate_auto_diagnosis(
    *,
    category: str,
    demo_worked: str,
    has_pytest_asserts: str,
    description: str,
    failed_stage: str,
    running_files: list[str],
    trace_tail: str,
) -> tuple[str, str]:
    """Run deterministic heuristics over ticket context and return (auto_diagnosis, initial_status)."""
    tail_low = (trace_tail or "").lower()
    desc_low = (description or "").lower()
    combined = f"{category} {failed_stage} {desc_low} {tail_low}"

    hints: list[str] = []
    if "no tests ran" in tail_low or "collected 0 items" in tail_low or "no — auto-generate" in has_pytest_asserts.lower():
        hints.append(
            "No runnable `def test_*` assertions were collected — AegisCI's Auto-Test Synthesizer rule can generate starter regression tests before locking SHA-256 hashes."
        )
    if "modulenotfounderror" in tail_low or "importerror" in tail_low or "import file mismatch" in tail_low:
        hints.append(
            "Detected module/import resolution mismatch in the test suite; check package layout or third-party dependencies (`install_deps` / Environment Guard)."
        )
    if "syntaxerror" in tail_low or "indentationerror" in tail_low:
        hints.append(
            "SyntaxError prevented pytest collection; ensure the failing module path is included as a target file."
        )
    if "503" in tail_low or "unavailable" in tail_low or "quota" in tail_low or "429" in tail_low:
        hints.append(
            "Upstream Gemini API capacity or rate-limit interruption detected during repair; retrying after backoff usually succeeds."
        )
    if "healed solution" in category.lower() or "failed to load" in category.lower():
        hints.append(
            "Verify checkpoint status returned HEALED (`status=COMPLETED`) and check `My History` / `Unified Diff` if the container restarted mid-run."
        )
    if "zip" in category.lower() or "repo" in category.lower():
        hints.append(
            "Ensure archive is under 15 MB compressed (40 MB extracted), uses valid relative paths without `..`, and GitHub URLs match `https://github.com/owner/repo`."
        )
    if demo_worked.lower() == "no":
        hints.append(
            "Baseline demo run also reported an issue; check `/api/health` and host writable data directory / API key configuration."
        )

    if not hints:
        stage_note = f" at stage '{failed_stage}'" if failed_stage else ""
        files_note = f" across {len(running_files)} file(s)" if running_files else ""
        hints.append(
            f"Captured diagnostics{stage_note}{files_note} under category '{category}'. Pattern logged to Self-Upgrade queue for automated triage."
        )

    diagnosis = " ".join(hints)
    status = "AUTO-TRIAGED" if len(hints) >= 1 and hints[0].startswith(("No runnable", "Detected", "SyntaxError", "Upstream", "Verify", "Ensure")) else "OPEN"
    return diagnosis, status


def create_ticket(
    *,
    user_id: str,
    category: str,
    demo_worked: str,
    has_pytest_asserts: str,
    description: str,
    thread_id: str = "",
    failed_stage: str = "",
    running_files: list[str] | None = None,
    trace_tail: str = "",
    screenshot_filename: str | None = None,
    screenshot_bytes: bytes | None = None,
    db_path: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate optional screenshot, auto-diagnose, store ticket, and enqueue for Self-Upgrade."""
    ticket_id = f"tkt_{secrets.token_hex(5)}"
    files_list = [str(f) for f in (running_files or []) if str(f).strip()][:50]

    screenshot_path = ""
    if screenshot_bytes:
        screenshot_path = save_ticket_screenshot(
            ticket_id, screenshot_filename, screenshot_bytes, data_dir=data_dir
        )

    auto_diagnosis, initial_status = generate_auto_diagnosis(
        category=category,
        demo_worked=demo_worked,
        has_pytest_asserts=has_pytest_asserts,
        description=description,
        failed_stage=failed_stage,
        running_files=files_list,
        trace_tail=trace_tail,
    )
    created_at = _utc_now()
    files_json = json.dumps(files_list)

    conn = _connect(db_path)
    try:
        conn.execute(
            """
            INSERT INTO tickets (
                ticket_id, user_id, category, demo_worked, has_pytest_asserts,
                description, thread_id, failed_stage, running_files_json,
                trace_tail, screenshot_path, auto_diagnosis, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ticket_id,
                user_id,
                category.strip()[:80],
                demo_worked.strip()[:40],
                has_pytest_asserts.strip()[:60],
                description.strip()[:4000],
                thread_id.strip()[:80],
                failed_stage.strip()[:80],
                files_json,
                (trace_tail or "")[-12000:],
                screenshot_path,
                auto_diagnosis,
                initial_status,
                created_at,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    enqueue_ticket_pattern(
        ticket_id=ticket_id,
        category=category,
        failed_stage=failed_stage,
        trace_tail=trace_tail,
        auto_diagnosis=auto_diagnosis,
    )

    return {
        "ticket_id": ticket_id,
        "user_id": user_id,
        "category": category,
        "demo_worked": demo_worked,
        "has_pytest_asserts": has_pytest_asserts,
        "description": description.strip()[:4000],
        "thread_id": thread_id.strip()[:80],
        "failed_stage": failed_stage.strip()[:80],
        "running_files": files_list,
        "trace_tail": (trace_tail or "")[-12000:],
        "has_screenshot": bool(screenshot_path),
        "screenshot_url": f"/api/tickets/{ticket_id}/screenshot" if screenshot_path else "",
        "auto_diagnosis": auto_diagnosis,
        "status": initial_status,
        "created_at": created_at,
    }


def _row_to_ticket(row: sqlite3.Row) -> dict[str, Any]:
    try:
        files = json.loads(row["running_files_json"] or "[]")
    except json.JSONDecodeError:
        files = []
    has_shot = bool(row["screenshot_path"] and Path(row["screenshot_path"]).is_file())
    return {
        "ticket_id": row["ticket_id"],
        "user_id": row["user_id"],
        "category": row["category"],
        "demo_worked": row["demo_worked"],
        "has_pytest_asserts": row["has_pytest_asserts"],
        "description": row["description"],
        "thread_id": row["thread_id"],
        "failed_stage": row["failed_stage"],
        "running_files": files,
        "trace_tail": row["trace_tail"],
        "has_screenshot": has_shot,
        "screenshot_url": f"/api/tickets/{row['ticket_id']}/screenshot" if has_shot else "",
        "auto_diagnosis": row["auto_diagnosis"],
        "status": row["status"],
        "created_at": row["created_at"],
    }


def list_user_tickets(
    user_id: str,
    *,
    limit: int = 50,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return tickets scoped strictly to user_id, newest first."""
    conn = _connect(db_path)
    try:
        rows = conn.execute(
            """
            SELECT * FROM tickets
            WHERE user_id = ?
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (user_id, limit),
        ).fetchall()
    finally:
        conn.close()
    return [_row_to_ticket(r) for r in rows]


def get_ticket_screenshot_path(
    user_id: str,
    ticket_id: str,
    *,
    db_path: str | Path | None = None,
) -> Path | None:
    """Return screenshot Path if owned by user_id and file exists."""
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT screenshot_path FROM tickets WHERE ticket_id = ? AND user_id = ?",
            (ticket_id, user_id),
        ).fetchone()
    finally:
        conn.close()
    if not row or not row["screenshot_path"]:
        return None
    p = Path(row["screenshot_path"])
    return p if p.is_file() else None


def resolve_ticket(
    user_id: str,
    ticket_id: str,
    resolution_note: str = "",
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Mark a user's ticket as RESOLVED and optionally store the resolution in Self-Upgrade FTS5."""
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM tickets WHERE ticket_id = ? AND user_id = ?",
            (ticket_id, user_id),
        ).fetchone()
        if not row:
            return None
        conn.execute(
            "UPDATE tickets SET status = 'RESOLVED' WHERE ticket_id = ? AND user_id = ?",
            (ticket_id, user_id),
        )
        conn.commit()
        updated = conn.execute(
            "SELECT * FROM tickets WHERE ticket_id = ? AND user_id = ?",
            (ticket_id, user_id),
        ).fetchone()
    finally:
        conn.close()

    if resolution_note and resolution_note.strip():
        upsert_learned_pattern(
            source_type="ticket_resolution",
            error_signature=f"{row['category']} {row['failed_stage']}".strip(),
            ast_pattern=", ".join(json.loads(row["running_files_json"] or "[]")[:5]),
            root_cause=row["auto_diagnosis"] or row["description"][:300],
            verified_diff=resolution_note.strip()[:2000],
        )
    return _row_to_ticket(updated) if updated else None


def list_all_tickets(
    *,
    status_filter: str | None = None,
    limit: int = 200,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return all tickets across all users for the Admin Ticket Inbox."""
    conn = _connect(db_path)
    try:
        clean_filter = (status_filter or "").strip().upper()
        if clean_filter in ("OPEN", "AUTO-TRIAGED", "RESOLVED"):
            rows = conn.execute(
                "SELECT * FROM tickets WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                (clean_filter, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM tickets ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()

        counts_rows = conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM tickets GROUP BY status"
        ).fetchall()
    finally:
        conn.close()

    counts = {"total": 0, "open": 0, "auto_triaged": 0, "resolved": 0}
    for cr in counts_rows:
        st = str(cr["status"] or "").upper()
        n = int(cr["cnt"] or 0)
        counts["total"] += n
        if st == "OPEN":
            counts["open"] += n
        elif st == "AUTO-TRIAGED":
            counts["auto_triaged"] += n
        elif st == "RESOLVED":
            counts["resolved"] += n

    tickets = []
    for row in rows:
        item = _row_to_ticket(row)
        item["admin_screenshot_url"] = (
            f"/api/admin/tickets/{item['ticket_id']}/screenshot"
            if item["has_screenshot"]
            else ""
        )
        tickets.append(item)
    return {"counts": counts, "tickets": tickets}


def get_any_ticket_screenshot_path(
    ticket_id: str,
    *,
    db_path: str | Path | None = None,
) -> Path | None:
    """Return screenshot Path for any ticket (used by Admin Ticket Inbox)."""
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT screenshot_path FROM tickets WHERE ticket_id = ?",
            (ticket_id,),
        ).fetchone()
    finally:
        conn.close()
    if not row or not row["screenshot_path"]:
        return None
    p = Path(row["screenshot_path"])
    return p if p.is_file() else None


def admin_resolve_ticket(
    ticket_id: str,
    resolution_note: str = "",
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Mark any ticket RESOLVED by admin and feed optional resolution note to Self-Upgrade FTS5."""
    conn = _connect(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM tickets WHERE ticket_id = ?",
            (ticket_id,),
        ).fetchone()
        if not row:
            return None
        conn.execute(
            "UPDATE tickets SET status = 'RESOLVED' WHERE ticket_id = ?",
            (ticket_id,),
        )
        conn.commit()
        updated = conn.execute(
            "SELECT * FROM tickets WHERE ticket_id = ?",
            (ticket_id,),
        ).fetchone()
    finally:
        conn.close()

    if resolution_note and resolution_note.strip():
        upsert_learned_pattern(
            source_type="admin_ticket_resolution",
            error_signature=f"{row['category']} {row['failed_stage']}".strip(),
            ast_pattern=", ".join(json.loads(row["running_files_json"] or "[]")[:5]),
            root_cause=row["auto_diagnosis"] or row["description"][:300],
            verified_diff=resolution_note.strip()[:2000],
        )
    return _row_to_ticket(updated) if updated else None
