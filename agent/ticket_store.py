from __future__ import annotations

import json
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.self_upgrade import enqueue_ticket_pattern, upsert_learned_pattern
from agent.storage import (
    blob_media_type,
    get_blob,
    put_blob,
    resolve_data_subdir,
    resolve_storage_path,
)
from agent.db import (
    get_ticket_row,
    insert_ticket_row,
    list_ticket_rows,
    update_ticket_status_row,
)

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
    """Validate optional screenshot, store blob via storage.py, auto-diagnose, and store ticket in db.py."""
    ticket_id = f"tkt_{secrets.token_hex(5)}"
    files_list = [str(f) for f in (running_files or []) if str(f).strip()][:50]
    custom_root = Path(db_path).resolve().parent if db_path is not None else data_dir

    screenshot_key = ""
    if screenshot_bytes:
        ext = detect_screenshot_ext(screenshot_filename, screenshot_bytes)
        screenshot_key = put_blob(
            f"tickets/{user_id}/{ticket_id}{ext}",
            screenshot_bytes,
            content_type=blob_media_type(f"shot{ext}"),
            custom_dir=custom_root,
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
    insert_ticket_row(
        ticket_id=ticket_id,
        user_id=user_id,
        category=category.strip()[:80],
        demo_worked=demo_worked.strip()[:40],
        has_pytest_asserts=has_pytest_asserts.strip()[:60],
        description=description.strip()[:4000],
        thread_id=thread_id.strip()[:80],
        failed_stage=failed_stage.strip()[:80],
        running_files=files_list,
        trace_tail=(trace_tail or "")[-12000:],
        screenshot_key=screenshot_key,
        auto_diagnosis=auto_diagnosis,
        status=initial_status,
        created_at=created_at,
        custom_dir=custom_root,
    )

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
        "has_screenshot": bool(screenshot_key),
        "screenshot_url": f"/api/tickets/{ticket_id}/screenshot" if screenshot_key else "",
        "auto_diagnosis": auto_diagnosis,
        "status": initial_status,
        "created_at": created_at,
    }


def _row_to_ticket(row: dict[str, Any] | sqlite3.Row) -> dict[str, Any]:
    r = dict(row)
    try:
        files = json.loads(r.get("running_files_json") or "[]")
    except json.JSONDecodeError:
        files = []
    shot_key = str(r.get("screenshot_key") or r.get("screenshot_path") or "")
    has_shot = bool(shot_key)
    return {
        "ticket_id": r["ticket_id"],
        "user_id": r["user_id"],
        "category": r["category"],
        "demo_worked": r["demo_worked"],
        "has_pytest_asserts": r["has_pytest_asserts"],
        "description": r["description"],
        "thread_id": r["thread_id"],
        "failed_stage": r["failed_stage"],
        "running_files": files,
        "trace_tail": r["trace_tail"],
        "has_screenshot": has_shot,
        "screenshot_url": f"/api/tickets/{r['ticket_id']}/screenshot" if has_shot else "",
        "auto_diagnosis": r["auto_diagnosis"],
        "status": r["status"],
        "created_at": r["created_at"],
    }


def list_user_tickets(
    user_id: str,
    *,
    limit: int = 50,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return tickets scoped strictly to user_id, newest first."""
    custom_root = Path(db_path).resolve().parent if db_path is not None else None
    rows = list_ticket_rows(user_id, limit=limit, custom_dir=custom_root)
    return [_row_to_ticket(r) for r in rows]


def get_ticket_screenshot_blob(
    user_id: str,
    ticket_id: str,
    *,
    db_path: str | Path | None = None,
) -> tuple[bytes, str] | None:
    """Return (bytes, content_type) if ticket is owned by user_id and blob exists."""
    custom_root = Path(db_path).resolve().parent if db_path is not None else None
    row = get_ticket_row(ticket_id, user_id=user_id, custom_dir=custom_root)
    if not row:
        return None
    key = str(row.get("screenshot_key") or "")
    if not key:
        return None
    data = get_blob(key, custom_dir=custom_root)
    if not data:
        return None
    return data, blob_media_type(key)


def get_ticket_screenshot_path(
    user_id: str,
    ticket_id: str,
    *,
    db_path: str | Path | None = None,
) -> Path | None:
    """Legacy local file path helper for isolated unit tests."""
    custom_root = Path(db_path).resolve().parent if db_path is not None else None
    row = get_ticket_row(ticket_id, user_id=user_id, custom_dir=custom_root)
    if not row or not row.get("screenshot_key"):
        return None
    key = str(row["screenshot_key"])
    from agent.storage import get_data_dir

    p = (get_data_dir(custom_root) / "blobs" / key).resolve()
    return p if p.is_file() else None


def resolve_ticket(
    user_id: str,
    ticket_id: str,
    resolution_note: str = "",
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Mark a user's ticket RESOLVED and optionally feed resolution into Self-Upgrade memory."""
    custom_root = Path(db_path).resolve().parent if db_path is not None else None
    row = get_ticket_row(ticket_id, user_id=user_id, custom_dir=custom_root)
    if not row:
        return None
    updated = update_ticket_status_row(ticket_id, "RESOLVED", user_id=user_id, custom_dir=custom_root)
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
    custom_root = Path(db_path).resolve().parent if db_path is not None else None
    clean_filter = (status_filter or "").strip().upper()
    rows = list_ticket_rows(
        None,
        status_filter=clean_filter if clean_filter in ("OPEN", "AUTO-TRIAGED", "RESOLVED") else None,
        limit=limit,
        custom_dir=custom_root,
    )
    all_rows = list_ticket_rows(None, limit=1000, custom_dir=custom_root)
    counts = {"total": 0, "open": 0, "auto_triaged": 0, "resolved": 0}
    for r in all_rows:
        st = str(r.get("status") or "").upper()
        counts["total"] += 1
        if st == "OPEN":
            counts["open"] += 1
        elif st == "AUTO-TRIAGED":
            counts["auto_triaged"] += 1
        elif st == "RESOLVED":
            counts["resolved"] += 1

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


def get_any_ticket_screenshot_blob(
    ticket_id: str,
    *,
    db_path: str | Path | None = None,
) -> tuple[bytes, str] | None:
    """Return (bytes, content_type) for any ticket (Admin Ticket Inbox)."""
    custom_root = Path(db_path).resolve().parent if db_path is not None else None
    row = get_ticket_row(ticket_id, custom_dir=custom_root)
    if not row or not row.get("screenshot_key"):
        return None
    key = str(row["screenshot_key"])
    data = get_blob(key, custom_dir=custom_root)
    if not data:
        return None
    return data, blob_media_type(key)


def get_any_ticket_screenshot_path(
    ticket_id: str,
    *,
    db_path: str | Path | None = None,
) -> Path | None:
    """Legacy local file path helper for any ticket."""
    custom_root = Path(db_path).resolve().parent if db_path is not None else None
    row = get_ticket_row(ticket_id, custom_dir=custom_root)
    if not row or not row.get("screenshot_key"):
        return None
    from agent.storage import get_data_dir

    p = (get_data_dir(custom_root) / "blobs" / str(row["screenshot_key"])).resolve()
    return p if p.is_file() else None


def admin_resolve_ticket(
    ticket_id: str,
    resolution_note: str = "",
    *,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Mark any ticket RESOLVED by admin and feed optional resolution note to Self-Upgrade memory."""
    custom_root = Path(db_path).resolve().parent if db_path is not None else None
    row = get_ticket_row(ticket_id, custom_dir=custom_root)
    if not row:
        return None
    updated = update_ticket_status_row(ticket_id, "RESOLVED", custom_dir=custom_root)
    if resolution_note and resolution_note.strip():
        upsert_learned_pattern(
            source_type="admin_ticket_resolution",
            error_signature=f"{row['category']} {row['failed_stage']}".strip(),
            ast_pattern=", ".join(json.loads(row["running_files_json"] or "[]")[:5]),
            root_cause=row["auto_diagnosis"] or row["description"][:300],
            verified_diff=resolution_note.strip()[:2000],
        )
    return _row_to_ticket(updated) if updated else None
