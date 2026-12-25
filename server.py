import asyncio
import base64
import binascii
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import zlib
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse, RedirectResponse, StreamingResponse
from pydantic import BaseModel

from agent.benchmarks import (
    POPULAR_GITHUB_REPOS,
    load_github_benchmarks,
    normalize_repo_slug,
    upsert_github_benchmark,
)
from agent.repo_catalog import HACKATHON_REPO_CATALOG
from agent.engine import Command
from agent.env_manager import is_dep_install_allowed
from agent.graph import open_compiled_graph
from agent.memory import list_learned_fixes
from agent.sandbox_guard import validate_custom_code, validate_workspace_files
from agent.self_upgrade import (
    ZIP_EXTRACT_MAX_BYTES,
    ZIP_UPLOAD_MAX_BYTES,
    download_public_github_zipball,
    fetch_github_repo_to_workspace,
    get_self_upgrade_status,
    record_rule_hit,
    safe_extract_repo_zip,
    upsert_learned_pattern,
)
from agent.state import AgentState
from agent.db import (
    db_backend_mode,
    delete_checkpoint,
    ensure_schema,
    load_checkpoint,
    save_checkpoint,
)
from agent.storage import (
    get_blob,
    get_download_url,
    put_blob,
    put_blob_file,
    storage_backend_mode,
)
from agent.ticket_store import (
    MAX_SCREENSHOT_BYTES,
    admin_resolve_ticket,
    create_ticket,
    get_any_ticket_screenshot_blob,
    get_any_ticket_screenshot_path,
    get_ticket_screenshot_blob,
    get_ticket_screenshot_path,
    list_all_tickets,
    list_user_tickets,
    resolve_ticket,
)
from agent.tools import hash_test_files
from agent.user_store import (
    authenticate_email_account,
    clear_user_history,
    create_debug_session,
    create_email_account,
    delete_debug_session,
    ensure_user_id,
    get_debug_detail,
    get_user_profile,
    is_valid_user_id,
    list_user_sessions,
    reconcile_stale_running_sessions,
    save_user_profile,
    update_debug_result,
    user_id_for_github_id,
    user_id_for_google_sub,
)

BASE_DIR = Path(__file__).resolve().parent
STATIC_INDEX = BASE_DIR / "static" / "index.html"
STATIC_LOGIN = BASE_DIR / "static" / "login.html"
SESSION_COOKIE_NAME = "aegis_session"
GITHUB_OAUTH_STATE_COOKIE = "aegis_oauth_state"
SESSION_TTL_SECONDS = 7 * 24 * 3600
_RUNTIME_SESSION_SECRET = secrets.token_hex(32)
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

MAX_CONCURRENT_RUNS = 2
RATE_LIMIT_MAX_RUNS = int(os.getenv("RATE_LIMIT_MAX_RUNS", "120"))
RATE_LIMIT_WINDOW_SECONDS = 600
ORPHAN_WORKSPACE_AGE_SECONDS = 900
MAX_ARCHIVE_BYTES = 250 * 1024 * 1024
MAX_EXTRACTED_BYTES = 100 * 1024 * 1024
MAX_ARCHIVE_ENTRIES = 10000
MAX_FIXTURE_FILE_BYTES = 1024 * 1024
CODE_EXTENSIONS = {".py"}
CONFIG_FILENAMES = {"pytest.ini", "pyproject.toml", "setup.cfg", "requirements.txt", "tox.ini"}
FIXTURE_EXTENSIONS = {
    ".json", ".yaml", ".yml", ".toml", ".txt", ".csv",
    ".html", ".htm", ".css", ".js", ".mjs", ".ts",
    ".sql", ".md", ".xml", ".svg", ".ini", ".cfg",
    ".tpl", ".j2", ".jinja", ".jinja2", ".docopt", ".tmpl", ".rst",
}
SKIP_ARCHIVE_PARTS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox",
    "dist", "build", "__MACOSX", "env_cache",
}
WORKSPACE_PREFIX = "ci_healer_"
ACTIVE_STATUSES = {"RUNNING"}

SCENARIOS: dict[str, dict[str, Any]] = {
    "multi_file_checkout": {
        "id": "multi_file_checkout",
        "title": "Multi-File Microservice Checkout (Flagship)",
        "description": (
            "5-file microservice (cart, tax, discounts, checkout, tests). "
            "Tests fail in tests/test_checkout.py while the root bug lives in utils/discounts.py."
        ),
        "dir": BASE_DIR / "demos" / "multi_file_checkout",
        "target_file": "",
        "preview_target": "utils/discounts.py",
        "test_file": "tests/test_checkout.py",
    },
    "zero_division": {
        "id": "zero_division",
        "title": "Zero Division Guard",
        "description": (
            "divide(10, 0) raises ZeroDivisionError instead of "
            "ValueError('Cannot divide by zero')."
        ),
        "dir": BASE_DIR / "demos" / "zero_division",
        "target_file": "calculator.py",
        "preview_target": "calculator.py",
        "test_file": "test_calculator.py",
    },
    "off_by_one": {
        "id": "off_by_one",
        "title": "Bulk Discount Off-by-One",
        "description": (
            "Discount thresholds use '>' instead of '>=' at 10 and 50 items, "
            "causing 2 failing tests."
        ),
        "dir": BASE_DIR / "demos" / "off_by_one",
        "target_file": "pricing.py",
        "preview_target": "pricing.py",
        "test_file": "test_pricing.py",
    },
    "unfixable_escalation": {
        "id": "unfixable_escalation",
        "title": "Contradictory Spec Escalation",
        "description": (
            "Tests assert both 'OK' and 'ERROR' for the exact same input, "
            "triggering 3 retries and escalation."
        ),
        "dir": BASE_DIR / "demos" / "unfixable_escalation",
        "target_file": "impossible.py",
        "preview_target": "impossible.py",
        "test_file": "test_impossible.py",
    },
}


class CustomFileItem(BaseModel):
    path: str
    content: str


class CreateRunRequest(BaseModel):
    scenario_id: str
    custom_code: str | None = None
    custom_tests: str | None = None
    custom_files: list[CustomFileItem] | None = None
    zip_base64: str | None = None
    repo_url: str | None = None
    install_deps: bool | None = None


class DecisionRequest(BaseModel):
    decision: Literal["approve", "reject"]


class GoogleAuthRequest(BaseModel):
    credential: str


class EmailSignupRequest(BaseModel):
    email: str
    password: str
    name: str | None = ""


class EmailLoginRequest(BaseModel):
    email: str
    password: str


class RepoRunRequest(BaseModel):
    repo_url: str
    install_deps: bool | None = None


class ResolveTicketRequest(BaseModel):
    resolution_note: str = ""


@dataclass
class RunRecord:
    thread_id: str
    scenario_id: str
    workspace_dir: Path
    user_id: str = ""
    debug_id: str = ""
    research_id: str = ""
    repo_url: str = ""
    py_files: int = 0
    auto_ticket_id: str = ""
    status: str = "RUNNING"
    created_at: float = field(default_factory=time.time)
    events: list[dict[str, Any]] = field(default_factory=list)
    condition: threading.Condition = field(default_factory=threading.Condition)


RUNS: dict[str, RunRecord] = {}
APPLIED_RECEIPTS: dict[str, dict[str, Any]] = {}
RATE_WINDOWS: dict[str, deque[float]] = defaultdict(deque)
RUNS_LOCK = threading.Lock()

app = FastAPI(title="AegisCI — Autonomous CI/CD Failure Healer", version="5.2.0")
ensure_schema()
reconcile_stale_running_sessions(set(), max_age_seconds=0)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


def _is_emergency_paused() -> bool:
    return os.getenv("EMERGENCY_PAUSE", "false").strip().lower() in (
        "true",
        "1",
        "yes",
        "on",
    )


def _google_client_id() -> str:
    return os.getenv("GOOGLE_CLIENT_ID", "").strip()


def _github_oauth_config() -> tuple[str, str]:
    return (
        os.getenv("GITHUB_CLIENT_ID", "").strip(),
        os.getenv("GITHUB_CLIENT_SECRET", "").strip(),
    )


def _session_secret_bytes() -> bytes:
    secret = os.getenv("SESSION_SECRET", "").strip() or _RUNTIME_SESSION_SECRET
    return secret.encode("utf-8")


def _sign_session(payload: dict[str, Any]) -> str:
    body = dict(payload)
    body["exp"] = int(time.time()) + SESSION_TTL_SECONDS
    raw = json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")
    b64 = base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")
    sig = hmac.new(_session_secret_bytes(), b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{b64}.{sig}"


def _verify_session_cookie(token: str | None) -> dict[str, Any] | None:
    if not token or "." not in token:
        return None
    b64, sig = token.split(".", 1)
    expected = hmac.new(_session_secret_bytes(), b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, sig):
        return None
    try:
        padded = b64 + "=" * (-len(b64) % 4)
        data = json.loads(base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8"))
        if not isinstance(data, dict):
            return None
        if int(data.get("exp", 0)) < int(time.time()):
            return None
        if not is_valid_user_id(data.get("user_id")):
            return None
        return data
    except Exception:
        return None


def _is_https_request(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    return request.url.scheme == "https" or proto == "https"


def _set_session_cookie(response: Response, request: Request, payload: dict[str, Any]) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=_sign_session(payload),
        max_age=SESSION_TTL_SECONDS,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request),
        path="/",
    )


def _resolve_tenant_user_id(
    request: Request,
    raw_user_id: str | None,
    *,
    strict_existing: bool = False,
) -> str:
    sess = _verify_session_cookie(request.cookies.get(SESSION_COOKIE_NAME))
    if sess and sess.get("provider") in ("google", "github", "email"):
        return str(sess["user_id"])

    if raw_user_id is not None and raw_user_id.strip():
        if not is_valid_user_id(raw_user_id):
            if strict_existing:
                raise HTTPException(status_code=404, detail="Debug session not found.")
            raise HTTPException(
                status_code=400,
                detail="Invalid X-Aegis-User-ID format. Expected usr_<16hex>.",
            )
        return raw_user_id.strip()

    if sess and is_valid_user_id(sess.get("user_id")):
        return str(sess["user_id"])
    return "" if strict_existing else ensure_user_id(None)


def _get_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        first_ip = forwarded.split(",")[0].strip()
        if first_ip:
            return first_ip
    return request.client.host if request.client else "unknown"


def _cleanup_workspace(workspace_dir: Path) -> None:
    shutil.rmtree(workspace_dir, ignore_errors=True)


def _sweep_orphaned_workspaces(
    max_age_seconds: int = ORPHAN_WORKSPACE_AGE_SECONDS,
) -> None:
    """Remove stale temp workspaces older than 15 minutes and expire abandoned runs."""
    now = time.time()
    temp_root = Path(tempfile.gettempdir())
    for candidate in temp_root.glob(f"{WORKSPACE_PREFIX}*"):
        try:
            if candidate.is_dir() and (now - candidate.stat().st_mtime) > max_age_seconds:
                _cleanup_workspace(candidate)
        except OSError:
            continue

    with RUNS_LOCK:
        active_thread_ids: set[str] = set()
        for run in RUNS.values():
            age = now - run.created_at
            if run.status == "PAUSED_FOR_APPROVAL" and age > max_age_seconds:
                with run.condition:
                    run.status = "ERROR"
                    run.condition.notify_all()
                update_debug_result(run.user_id, run.debug_id, status="EXPIRED")
                _cleanup_workspace(run.workspace_dir)
            elif run.status == "RUNNING" and age > 600:
                with run.condition:
                    run.status = "ERROR"
                    run.condition.notify_all()
                update_debug_result(run.user_id, run.debug_id, status="TIMEOUT")
                _cleanup_workspace(run.workspace_dir)
            elif run.status == "RUNNING":
                active_thread_ids.add(run.thread_id)
    reconcile_stale_running_sessions(active_thread_ids, max_age_seconds=600)


def _count_active_runs() -> int:
    return sum(1 for run in RUNS.values() if run.status in ACTIVE_STATUSES)


def _should_extract_member(rel: str, file_size: int) -> bool:
    """Keep Python source/tests and lightweight config/fixtures; skip heavy binary assets."""
    parts = [p for p in rel.split("/") if p]
    if any(part in SKIP_ARCHIVE_PARTS for part in parts):
        return False
    p = Path(rel)
    if p.name.startswith("._") or (p.name.startswith(".env") and p.name != ".env.example"):
        return False
    ext = p.suffix.lower()
    if ext in CODE_EXTENSIONS or p.name in CONFIG_FILENAMES:
        return True
    if ext in FIXTURE_EXTENSIONS and file_size <= MAX_FIXTURE_FILE_BYTES:
        return True
    return False


def _safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    strip_top_dir: bool = False,
) -> None:
    """Safely extract Python code & lightweight configs from zip_path into dest_dir."""
    if zip_path.stat().st_size > MAX_ARCHIVE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Archive exceeds {MAX_ARCHIVE_BYTES // (1024 * 1024)} MB limit.",
        )

    try:
        zf = zipfile.ZipFile(zip_path)
    except (zipfile.BadZipFile, OSError, EOFError, zlib.error) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid ZIP archive: {exc}") from exc

    dest_root = dest_dir.resolve()
    total_uncompressed = 0
    entries = 0

    with zf:
        candidates: list[tuple[zipfile.ZipInfo, str, list[str]]] = []
        always_skip_dirs = {
            ".git", ".venv", "venv", "node_modules", "__pycache__",
            ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", "__MACOSX",
        }
        for info in zf.infolist():
            if info.is_dir():
                continue
            if "\x00" in info.filename or any(ord(ch) < 32 for ch in info.filename):
                raise HTTPException(status_code=400, detail="Unsafe control characters detected in archive.")
            raw_norm = info.filename.replace("\\", "/")
            if raw_norm.startswith("/") or ".." in raw_norm.split("/") or re.match(r"^[A-Za-z]:", raw_norm):
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsafe path detected in archive: '{info.filename}'.",
                )
            raw_rel = raw_norm
            if not raw_rel or raw_rel.startswith("__MACOSX/"):
                continue
            parts = [p for p in raw_rel.split("/") if p]
            if not parts:
                continue
            filename = parts[-1]
            if filename.startswith("._") or (filename.startswith(".env") and filename != ".env.example"):
                continue
            if any(part in always_skip_dirs for part in parts):
                continue
            dot = filename.rfind(".")
            ext = filename[dot:].lower() if dot != -1 else ""
            if not (
                ext in CODE_EXTENSIONS
                or filename in CONFIG_FILENAMES
                or (ext in FIXTURE_EXTENSIONS and info.file_size <= MAX_FIXTURE_FILE_BYTES)
            ):
                continue
            candidates.append((info, raw_rel, parts))

        top_prefixes = {
            parts[0]
            for _, _, parts in candidates
            if len(parts) > 1
        }
        has_top_pkg = any(
            len(parts) == 2 and parts[1] == "__init__.py"
            for _, _, parts in candidates
        )
        should_strip = strip_top_dir or (
            len(top_prefixes) == 1
            and bool(candidates)
            and all(len(parts) > 1 for _, _, parts in candidates)
            and not has_top_pkg
        )

        for info, raw_rel, _ in candidates:
            rel = raw_rel.split("/", 1)[1] if (should_strip and "/" in raw_rel) else raw_rel
            if not rel or not _should_extract_member(rel, info.file_size):
                continue

            entries += 1
            if entries > MAX_ARCHIVE_ENTRIES:
                raise HTTPException(
                    status_code=400,
                    detail=f"Repository exceeds {MAX_ARCHIVE_ENTRIES} code/config files.",
                )
            if info.file_size > MAX_EXTRACTED_BYTES or (total_uncompressed + info.file_size) > MAX_EXTRACTED_BYTES:
                raise HTTPException(
                    status_code=400,
                    detail=f"Extracted code exceeds {MAX_EXTRACTED_BYTES // (1024 * 1024)} MB limit.",
                )

            out_path = (dest_root / rel).resolve()
            if not out_path.is_relative_to(dest_root):
                raise HTTPException(
                    status_code=400,
                    detail=f"Unsafe path detected in archive: '{info.filename}'.",
                )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                with zf.open(info) as src, open(out_path, "wb") as dst:
                    while True:
                        chunk = src.read(65536)
                        if not chunk:
                            break
                        total_uncompressed += len(chunk)
                        if total_uncompressed > MAX_EXTRACTED_BYTES:
                            raise HTTPException(
                                status_code=400,
                                detail=f"Extracted code exceeds {MAX_EXTRACTED_BYTES // (1024 * 1024)} MB limit.",
                            )
                        dst.write(chunk)
            except HTTPException:
                out_path.unlink(missing_ok=True)
                raise
            except (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError, OSError, UnicodeDecodeError) as exc:
                out_path.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=400,
                    detail=f"Corrupted ZIP archive entry '{info.filename}': {exc}",
                ) from exc


def _prepare_zip_path_workspace(
    zip_path: Path,
    workspace_dir: Path,
) -> tuple[str, str, bool]:
    """Validate, safely extract, and inspect a staged .zip file inside workspace_dir."""
    _safe_extract_zip(zip_path, workspace_dir)
    is_safe, reason = validate_workspace_files(workspace_dir)
    if not is_safe:
        raise HTTPException(status_code=400, detail=reason)
    test_hashes = hash_test_files(workspace_dir)
    first_test = next(iter(test_hashes), "") if len(test_hashes) == 1 else ""
    return "", first_test, (len(test_hashes) == 0)


def _prepare_zip_bytes_workspace(
    archive_bytes: bytes,
    workspace_dir: Path,
) -> tuple[str, str, bool]:
    """Validate, safely extract, and inspect raw ZIP archive bytes inside workspace_dir."""
    if len(archive_bytes) > MAX_ARCHIVE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Archive exceeds {MAX_ARCHIVE_BYTES // (1024 * 1024)} MB limit.",
        )

    fd, tmp_zip_str = tempfile.mkstemp(suffix=".zip")
    os.close(fd)
    tmp_zip = Path(tmp_zip_str)
    try:
        tmp_zip.write_bytes(archive_bytes)
        return _prepare_zip_path_workspace(tmp_zip, workspace_dir)
    finally:
        tmp_zip.unlink(missing_ok=True)


def _lookup_github_default_branch(owner: str, repo: str) -> str | None:
    """Query GitHub API for the repository's default branch if available."""
    api_url = f"https://api.github.com/repos/{owner}/{repo}"
    req = urllib.request.Request(
        api_url,
        headers={"User-Agent": "AegisCI/1.0", "Accept": "application/vnd.github+json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            branch = data.get("default_branch")
            return str(branch) if branch else None
    except Exception:
        return None


def _download_github_zip(repo_url: str, dest_zip: Path) -> None:
    """Validate a public GitHub repo URL and stream its archive ZIP safely to disk."""
    match = re.match(
        r"^https://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?(?:/tree/([A-Za-z0-9_./-]+))?/?$",
        repo_url.strip(),
    )
    if not match or (match.group(3) and ".." in match.group(3)):
        raise HTTPException(
            status_code=400,
            detail="Invalid GitHub URL. Use format: https://github.com/owner/repo",
        )

    owner, repo, branch = match.groups()
    if branch:
        candidates = [(branch, f"https://github.com/{owner}/{repo}/archive/refs/heads/{branch}.zip")]
    else:
        candidates = [
            ("HEAD", f"https://github.com/{owner}/{repo}/archive/HEAD.zip"),
            ("main", f"https://github.com/{owner}/{repo}/archive/refs/heads/main.zip"),
            ("master", f"https://github.com/{owner}/{repo}/archive/refs/heads/master.zip"),
        ]
    last_err = "Repository or branch not found."

    def _try_fetch(url: str, label: str) -> bool:
        nonlocal last_err
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "AegisCI/1.0"},
        )
        try:
            with urllib.request.urlopen(req, timeout=20) as resp, open(dest_zip, "wb") as out_file:
                total = 0
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_ARCHIVE_BYTES:
                        raise HTTPException(
                            status_code=400,
                            detail=f"GitHub repository archive exceeds {MAX_ARCHIVE_BYTES // (1024 * 1024)} MB limit.",
                        )
                    out_file.write(chunk)
                return True
        except urllib.error.HTTPError as exc:
            last_err = f"GitHub returned HTTP {exc.code} for branch '{label}'."
            return False
        except urllib.error.URLError as exc:
            raise HTTPException(
                status_code=400,
                detail=f"Could not reach GitHub: {exc.reason}",
            ) from exc

    for label, archive_url in candidates:
        if _try_fetch(archive_url, label):
            return

    if not branch:
        default_branch = _lookup_github_default_branch(owner, repo)
        if default_branch and default_branch not in ("main", "master"):
            custom_url = f"https://github.com/{owner}/{repo}/archive/refs/heads/{default_branch}.zip"
            if _try_fetch(custom_url, default_branch):
                return

    raise HTTPException(status_code=400, detail=last_err)


def _prepare_custom_workspace(body: CreateRunRequest, workspace_dir: Path) -> tuple[str, str, bool]:
    """Populate and validate workspace_dir for custom, zip, or github runs."""
    if body.scenario_id == "custom":
        if body.custom_files:
            if len(body.custom_files) > 200:
                raise HTTPException(status_code=400, detail="Maximum 200 files allowed.")
            root = workspace_dir.resolve()
            for item in body.custom_files:
                rel = item.path.replace("\\", "/").lstrip("/")
                if not rel.endswith(".py"):
                    raise HTTPException(
                        status_code=400,
                        detail=f"Only .py files are supported in Attach mode ('{rel}').",
                    )
                out_path = (root / rel).resolve()
                if not out_path.is_relative_to(root):
                    raise HTTPException(
                        status_code=400,
                        detail=f"Invalid file path '{item.path}'.",
                    )
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(item.content.rstrip() + "\n", encoding="utf-8")

            is_safe, reason = validate_workspace_files(workspace_dir)
            if not is_safe:
                raise HTTPException(status_code=400, detail=reason)
            test_hashes = hash_test_files(workspace_dir)
            auto_hunt = len(test_hashes) == 0
            first_test = next(iter(test_hashes), "") if len(test_hashes) == 1 else ""
            return "", first_test, auto_hunt

        code = body.custom_code or ""
        tests = body.custom_tests or ""
        is_safe, reason = validate_custom_code(code, tests)
        if not is_safe:
            raise HTTPException(status_code=400, detail=reason)
        (workspace_dir / "solution.py").write_text(code.rstrip() + "\n", encoding="utf-8")
        if tests.strip():
            (workspace_dir / "test_solution.py").write_text(
                tests.rstrip() + "\n", encoding="utf-8"
            )
            return "solution.py", "test_solution.py", False
        return "solution.py", "", True

    if body.scenario_id == "zip":
        if not body.zip_base64:
            raise HTTPException(status_code=400, detail="Please attach a .zip archive.")
        try:
            archive_bytes = base64.b64decode(body.zip_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 ZIP payload: {exc}") from exc
        return _prepare_zip_bytes_workspace(archive_bytes, workspace_dir)

    if body.scenario_id == "github":
        if not body.repo_url:
            raise HTTPException(status_code=400, detail="Please provide a public GitHub repository URL.")
        fd, tmp_zip_str = tempfile.mkstemp(suffix=".zip")
        os.close(fd)
        tmp_zip = Path(tmp_zip_str)
        try:
            _download_github_zip(body.repo_url, tmp_zip)
            _safe_extract_zip(tmp_zip, workspace_dir, strip_top_dir=True)
        finally:
            tmp_zip.unlink(missing_ok=True)
        is_safe, reason = validate_workspace_files(workspace_dir)
        if not is_safe:
            raise HTTPException(status_code=400, detail=reason)
        test_hashes = hash_test_files(workspace_dir)
        return "", "", (len(test_hashes) == 0)

    raise HTTPException(status_code=404, detail=f"Unknown scenario_id '{body.scenario_id}'.")


def _make_snapshot(
    run: RunRecord,
    state: dict[str, Any],
    *,
    active_node: str | None = None,
    interrupt_payload: dict[str, Any] | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    patch = state.get("current_patch") or {}
    traces = state.get("trace_events") or []
    ci_logs = state.get("ci_logs", "") or ""
    escalation_reason = state.get("escalation_reason") or ""
    escalation_tail = state.get("escalation_tail") or ""
    final_status = state.get("final_status", "") or ""
    if not escalation_reason and (
        run.status == "ESCALATED"
        or final_status.startswith("ESCALATED")
        or final_status in ("REJECTED_BY_HUMAN", "FINAL_CHECK_FAILED")
        or error
    ):
        escalation_reason = (
            error
            or (traces[-1].get("summary") if traces else "")
            or "Execution escalated without passing verification."
        )
    if not escalation_tail and ci_logs:
        escalation_tail = "\n".join(ci_logs.splitlines()[-30:])
    return {
        "thread_id": run.thread_id,
        "user_id": state.get("user_id") or run.user_id,
        "debug_id": state.get("debug_id") or run.debug_id,
        "research_id": state.get("research_id") or run.research_id,
        "research_report": state.get("research_report"),
        "scenario_id": run.scenario_id,
        "status": run.status,
        "active_node": active_node,
        "target_file": (interrupt_payload or {}).get("target_file")
        or state.get("target_file", ""),
        "inspected_files": state.get("inspected_files", []),
        "memory_hits": state.get("memory_hits", []),
        "safety_report": (interrupt_payload or {}).get("safety_report")
        or state.get("safety_report"),
        "critic_report": state.get("critic_report"),
        "trace_events": traces,
        "retry_count": state.get("retry_count", 0),
        "test_status": state.get("test_status", "PENDING"),
        "final_status": final_status,
        "escalation_reason": escalation_reason,
        "escalation_tail": escalation_tail,
        "auto_ticket_id": run.auto_ticket_id,
        "diff_text": (interrupt_payload or {}).get("diff")
        or state.get("diff_text", ""),
        "explanation": (interrupt_payload or {}).get("explanation")
        or patch.get("explanation", ""),
        "fixed_code": patch.get("fixed_code", ""),
        "ci_logs": ci_logs,
        "llm_usage": state.get("llm_usage"),
        "swe_trajectory": state.get("swe_trajectory") or [],
        "error": error,
    }


def _push_event(run: RunRecord, snapshot: dict[str, Any]) -> None:
    with run.condition:
        run.events.append(snapshot)
        run.condition.notify_all()


def _execute_run(run: RunRecord, input_or_command: AgentState | Command) -> None:
    config = {"configurable": {"thread_id": run.thread_id}}
    latest_state: dict[str, Any] = {}
    live_traces: list[dict[str, Any]] = []

    def on_live_trace(evt: dict[str, Any]) -> None:
        live_traces.append(evt)
        stream_state = dict(latest_state)
        stream_state["trace_events"] = list(live_traces)
        if evt.get("llm_usage"):
            stream_state["llm_usage"] = evt["llm_usage"]
        with run.condition:
            run.status = "RUNNING"
        _push_event(run, _make_snapshot(run, stream_state, active_node=evt.get("node")))

    if isinstance(input_or_command, dict):
        latest_state.update(input_or_command)
        input_or_command["_on_trace"] = on_live_trace

    def on_update(evt: dict[str, Any]) -> None:
        evt_type = evt["event_type"]
        state = evt["state"]
        latest_state.clear()
        latest_state.update(state)

        if evt_type == "node":
            if state.get("research_id"):
                run.research_id = state["research_id"]
            with run.condition:
                run.status = "RUNNING"
            _push_event(run, _make_snapshot(run, state, active_node=evt["node"]))
        elif evt_type == "interrupt":
            if state.get("research_id"):
                run.research_id = state["research_id"]
            with run.condition:
                run.status = "PAUSED_FOR_APPROVAL"
            safety = (evt.get("interrupt_payload") or {}).get("safety_report") or state.get("safety_report") or {}
            update_debug_result(
                run.user_id,
                run.debug_id,
                unified_diff=(evt.get("interrupt_payload") or {}).get("diff") or state.get("diff_text", ""),
                status="PAUSED_FOR_APPROVAL",
                test_integrity=safety.get("test_integrity"),
                confidence_score=safety.get("confidence_score"),
            )
            try:
                save_checkpoint(
                    run.thread_id,
                    run.user_id,
                    "PAUSED_FOR_APPROVAL",
                    {
                        "repo_dir": state.get("repo_dir", ""),
                        "scenario_id": run.scenario_id,
                        "user_id": run.user_id,
                        "debug_id": run.debug_id,
                        "research_id": run.research_id,
                        "target_file": state.get("target_file", ""),
                        "test_file": state.get("test_file", ""),
                        "file_contents": state.get("file_contents", ""),
                        "test_hashes": state.get("test_hashes") or {},
                        "current_patch": state.get("current_patch") or {},
                        "staged_patches": state.get("staged_patches") or {},
                        "diff_text": (evt.get("interrupt_payload") or {}).get("diff") or state.get("diff_text", ""),
                        "safety_report": safety,
                        "triage_report": state.get("triage_report") or {},
                        "research_report": state.get("research_report") or {},
                        "trace_events": state.get("trace_events") or [],
                    },
                )
            except Exception:
                pass
            _push_event(
                run,
                _make_snapshot(
                    run,
                    state,
                    active_node="human_approval",
                    interrupt_payload=evt.get("interrupt_payload"),
                ),
            )
        elif evt_type == "complete":
            if state.get("research_id"):
                run.research_id = state["research_id"]
            final_status = state.get("final_status", "")
            terminal_status = (
                "ESCALATED"
                if final_status.startswith("ESCALATED")
                or final_status in ("REJECTED_BY_HUMAN", "FINAL_CHECK_FAILED")
                else "COMPLETED"
            )
            patch = state.get("current_patch") or {}
            staged_patches = state.get("staged_patches") or {}
            safety = state.get("safety_report") or {}
            if final_status == "HEALED":
                if len(staged_patches) > 1:
                    healed_code = "\n\n".join(
                        f"# === {rel} ===\n{code}"
                        for rel, code in sorted(staged_patches.items())
                    )
                elif len(staged_patches) == 1:
                    healed_code = next(iter(staged_patches.values()))
                else:
                    healed_code = patch.get("fixed_code", "")
            elif final_status == "ALREADY_PASSED":
                healed_code = state.get("file_contents", "")
            else:
                healed_code = ""
            update_debug_result(
                run.user_id,
                run.debug_id,
                healed_code=healed_code,
                unified_diff=state.get("diff_text", ""),
                status=final_status or terminal_status,
                test_integrity=safety.get("test_integrity"),
                confidence_score=safety.get("confidence_score"),
            )
            with run.condition:
                run.status = terminal_status
            if (
                terminal_status == "ESCALATED"
                and final_status != "REJECTED_BY_HUMAN"
                and not run.auto_ticket_id
                and os.getenv("AUTO_TICKET_ON_ESCALATION", "true").lower() in ("1", "true", "yes")
            ):
                try:
                    esc_reason = state.get("escalation_reason") or final_status or "Escalated during CI verification."
                    esc_tail = state.get("escalation_tail") or "\n".join((state.get("ci_logs") or "").splitlines()[-30:])
                    target_label = run.repo_url or state.get("target_file") or run.scenario_id
                    auto_tkt = create_ticket(
                        user_id=run.user_id or "usr_system_auto",
                        category="Triage Escalated",
                        demo_worked="Yes",
                        has_pytest_asserts="Yes" if state.get("test_hashes") else "No — auto-generate tests",
                        description=f"Auto-registered escalation for {target_label} ({final_status}): {esc_reason}",
                        thread_id=run.thread_id,
                        failed_stage=final_status or "ESCALATED",
                        running_files=[target_label] if target_label else [],
                        trace_tail=esc_tail,
                    )
                    run.auto_ticket_id = str(auto_tkt.get("ticket_id") or "")
                    record_rule_hit("AUTO_TICKET_SOLUTION_SYNC")
                except Exception:
                    pass
            if (
                run.scenario_id == "github"
                and run.repo_url
                and normalize_repo_slug(run.repo_url).lower()
                in {item["repo"].lower() for item in POPULAR_GITHUB_REPOS}
            ):
                ci_text = state.get("ci_logs", "") or ""
                tests_passed = sum(int(n) for n in re.findall(r"\b(\d+)\s+passed\b", ci_text))
                tests_failed = sum(
                    int(n) for n in re.findall(r"\b(\d+)\s+(?:failed|error|errors)\b", ci_text)
                )
                traces = state.get("trace_events") or []
                triage_rep = state.get("triage_report") or {}
                last_summary = (traces[-1].get("summary") if traces else "") or triage_rep.get("error_summary", "")
                try:
                    upsert_github_benchmark(
                        {
                            "repo": normalize_repo_slug(run.repo_url),
                            "repo_url": run.repo_url,
                            "thread_id": run.thread_id,
                            "debug_id": run.debug_id,
                            "research_id": run.research_id,
                            "status": terminal_status,
                            "final_status": final_status or terminal_status,
                            "target_file": state.get("target_file") or "",
                            "confidence_score": safety.get("confidence_score"),
                            "score_summary": safety.get("score_summary") or "",
                            "test_integrity": safety.get("test_integrity")
                            or ("VERIFIED" if state.get("test_hashes") else ""),
                            "tests_passed": tests_passed,
                            "tests_failed": tests_failed,
                            "test_files": len(state.get("test_hashes") or {}),
                            "py_files": run.py_files,
                            "elapsed_s": round(time.time() - run.created_at, 2),
                            "summary": str(last_summary)[:240],
                        }
                    )
                except Exception:
                    pass
            _push_event(run, _make_snapshot(run, state))

    try:
        with open_compiled_graph() as graph:
            graph.invoke(input_or_command, config=config, on_update=on_update)
    except Exception as exc:
        update_debug_result(run.user_id, run.debug_id, status="ERROR")
        with run.condition:
            run.status = "ERROR"
        if (
            run.scenario_id == "github"
            and run.repo_url
            and normalize_repo_slug(run.repo_url).lower()
            in {item["repo"].lower() for item in POPULAR_GITHUB_REPOS}
        ):
            try:
                upsert_github_benchmark(
                    {
                        "repo": normalize_repo_slug(run.repo_url),
                        "repo_url": run.repo_url,
                        "thread_id": run.thread_id,
                        "debug_id": run.debug_id,
                        "research_id": run.research_id,
                        "status": "ERROR",
                        "final_status": "ERROR",
                        "target_file": latest_state.get("target_file") or "",
                        "confidence_score": None,
                        "score_summary": "",
                        "tests_passed": 0,
                        "tests_failed": 0,
                        "test_files": len(latest_state.get("test_hashes") or {}),
                        "py_files": run.py_files,
                        "elapsed_s": round(time.time() - run.created_at, 2),
                        "summary": str(exc)[:240],
                    }
                )
            except Exception:
                pass
        _push_event(run, _make_snapshot(run, latest_state, error=str(exc)))
    finally:
        if run.status in ("COMPLETED", "ESCALATED", "ERROR", "CANCELLED"):
            _cleanup_workspace(run.workspace_dir)
            venv_hint = str(latest_state.get("env_cache_key") or "")
            if venv_hint and Path(venv_hint).name.startswith("aegis_swe_venv_"):
                shutil.rmtree(venv_hint, ignore_errors=True)


def _wait_next_event(
    run: RunRecord, index: int, timeout: float = 15.0
) -> tuple[dict[str, Any] | None, str]:
    with run.condition:
        if index >= len(run.events):
            if run.status in ("COMPLETED", "ESCALATED", "ERROR", "CANCELLED"):
                return None, "DONE"
            run.condition.wait(timeout=timeout)
        if index < len(run.events):
            return run.events[index], "EVENT"
        if run.status in ("COMPLETED", "ESCALATED", "ERROR", "CANCELLED"):
            return None, "DONE"
        return None, "KEEPALIVE"


_NO_CACHE_HTML_HEADERS = {
    "Cache-Control": "no-cache, must-revalidate",
    "Pragma": "no-cache",
}

_FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="7" fill="#1868DB"/>'
    '<path d="M16 25s6.5-3.2 6.5-8V9.5L16 7 9.5 9.5V17c0 4.8 6.5 8 6.5 8z" '
    'fill="none" stroke="#FCA700" stroke-width="2.2" stroke-linejoin="round"/>'
    '<path d="M13 16.5l2 2 4-4" fill="none" stroke="#FFFFFF" stroke-width="2.2" '
    'stroke-linecap="round" stroke-linejoin="round"/>'
    '</svg>'
)


@app.get("/favicon.ico", include_in_schema=False)
def serve_favicon() -> Response:
    return Response(
        content=_FAVICON_SVG,
        media_type="image/svg+xml",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@app.get("/")
def serve_index() -> FileResponse:
    if not STATIC_INDEX.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found.")
    return FileResponse(STATIC_INDEX, headers=_NO_CACHE_HTML_HEADERS)


@app.get("/admin")
def serve_admin() -> FileResponse:
    if not STATIC_INDEX.exists():
        raise HTTPException(status_code=404, detail="static/index.html not found.")
    return FileResponse(STATIC_INDEX, headers=_NO_CACHE_HTML_HEADERS)


@app.get("/login")
def serve_login() -> FileResponse:
    if not STATIC_LOGIN.exists():
        raise HTTPException(status_code=404, detail="static/login.html not found.")
    return FileResponse(STATIC_LOGIN, headers=_NO_CACHE_HTML_HEADERS)


def _verify_google_id_token(credential: str, expected_client_id: str) -> dict[str, Any]:
    """Validate Google GIS ID token via Google's tokeninfo endpoint."""
    url = (
        "https://oauth2.googleapis.com/tokeninfo?"
        + urllib.parse.urlencode({"id_token": credential})
    )
    req = urllib.request.Request(url, headers={"User-Agent": "AegisCI/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            info = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired Google credential.") from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Google verification unavailable: {exc}") from exc

    if info.get("aud") != expected_client_id:
        raise HTTPException(status_code=401, detail="Google token audience mismatch.")
    if info.get("iss") not in ("accounts.google.com", "https://accounts.google.com"):
        raise HTTPException(status_code=401, detail="Invalid Google token issuer.")
    if str(info.get("email_verified", "")).lower() not in ("true", "1"):
        raise HTTPException(status_code=401, detail="Google email must be verified.")
    if not info.get("sub"):
        raise HTTPException(status_code=401, detail="Google token missing subject.")
    return info


def _is_admin_request(
    request: Request,
    x_aegis_admin_key: str | None = None,
) -> bool:
    """Authorize Admin Inbox strictly for verified owner OAuth email/login or AEGIS_ADMIN_KEY."""
    configured_key = os.getenv("AEGIS_ADMIN_KEY", "").strip()
    candidate_key = (
        x_aegis_admin_key
        or request.headers.get("X-Aegis-Admin-Key")
        or request.query_params.get("admin_key")
        or ""
    ).strip()
    if configured_key and candidate_key and hmac.compare_digest(configured_key, candidate_key):
        return True

    sess = _verify_session_cookie(request.cookies.get(SESSION_COOKIE_NAME))
    # Only trust OAuth-verified providers (Google/GitHub) so unverified self-signup emails cannot claim admin.
    if sess and sess.get("provider") in ("google", "github"):
        user_id = str(sess.get("user_id") or "")
        profile = get_user_profile(user_id) or {}
        email = str(profile.get("email") or sess.get("email") or "").strip().lower()
        gh_login = str(sess.get("github_login") or "").strip().lower()

        admin_emails = {
            e.strip().lower()
            for e in os.getenv("AEGIS_ADMIN_EMAILS", "atharvaborse15@gmail.com").split(",")
            if e.strip()
        }
        admin_logins = {
            g.strip().lower()
            for g in os.getenv("AEGIS_ADMIN_LOGINS", "atharva-borse").split(",")
            if g.strip()
        }
        if email and email in admin_emails:
            return True
        if gh_login and gh_login in admin_logins:
            return True

    return False


def _require_admin(request: Request, x_aegis_admin_key: str | None = None) -> None:
    if not _is_admin_request(request, x_aegis_admin_key=x_aegis_admin_key):
        raise HTTPException(
            status_code=403,
            detail="Admin access denied. Sign in with the owner Google or GitHub account.",
        )


@app.get("/api/auth/me")
def auth_me(
    request: Request,
    x_aegis_user_id: str | None = Header(default=None, alias="X-Aegis-User-ID"),
) -> dict[str, Any]:
    client_id = _google_client_id()
    gh_id, gh_sec = _github_oauth_config()
    github_enabled = bool(gh_id and gh_sec)
    is_admin = _is_admin_request(request)
    sess = _verify_session_cookie(request.cookies.get(SESSION_COOKIE_NAME))
    if sess and sess.get("provider") in ("google", "github", "email"):
        provider = str(sess["provider"])
        user_id = str(sess["user_id"])
        profile = get_user_profile(user_id) or {}
        return {
            "google_enabled": bool(client_id),
            "google_client_id": client_id,
            "github_enabled": github_enabled,
            "authenticated": True,
            "is_admin": is_admin,
            "provider": provider,
            "user": {
                "user_id": user_id,
                "name": profile.get("name") or sess.get("name") or "",
                "email": profile.get("email") or sess.get("email") or "",
                "picture": profile.get("picture") or sess.get("picture") or "",
                "github_login": sess.get("github_login") or "",
            },
        }

    guest_id = (
        str(sess["user_id"])
        if sess and is_valid_user_id(sess.get("user_id"))
        else (x_aegis_user_id.strip() if is_valid_user_id(x_aegis_user_id) else "")
    )
    return {
        "google_enabled": bool(client_id),
        "google_client_id": client_id,
        "github_enabled": github_enabled,
        "authenticated": bool(guest_id),
        "is_admin": is_admin,
        "provider": "guest",
        "user": {"user_id": guest_id, "name": "Guest Workspace", "email": "", "picture": ""}
        if guest_id
        else None,
    }


def _external_base_url(request: Request) -> str:
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip() or request.url.scheme
    host = (
        request.headers.get("x-forwarded-host", "").split(",")[0].strip()
        or request.headers.get("host", "").strip()
        or request.url.netloc
    )
    return f"{proto}://{host}".rstrip("/")


@app.get("/api/auth/github/start")
def auth_github_start(request: Request):
    gh_id, gh_sec = _github_oauth_config()
    if not (gh_id and gh_sec):
        return RedirectResponse(url="/login?error=github_not_configured", status_code=302)

    oauth_state = secrets.token_urlsafe(24)
    callback_url = f"{_external_base_url(request)}/api/auth/github/callback"
    params = urllib.parse.urlencode(
        {
            "client_id": gh_id,
            "redirect_uri": callback_url,
            "scope": "read:user user:email",
            "state": oauth_state,
        }
    )
    resp = RedirectResponse(
        url=f"https://github.com/login/oauth/authorize?{params}",
        status_code=302,
    )
    resp.set_cookie(
        key=GITHUB_OAUTH_STATE_COOKIE,
        value=oauth_state,
        max_age=600,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request),
        path="/",
    )
    return resp


def _github_api_json(url: str, access_token: str) -> Any:
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "AegisCI/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


@app.get("/api/auth/github/callback")
def auth_github_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
):
    if error:
        return RedirectResponse(url="/login?error=github_denied", status_code=302)

    gh_id, gh_sec = _github_oauth_config()
    expected_state = request.cookies.get(GITHUB_OAUTH_STATE_COOKIE) or ""
    if not (gh_id and gh_sec and code and state and expected_state and hmac.compare_digest(state, expected_state)):
        return RedirectResponse(url="/login?error=github_invalid_state", status_code=302)

    callback_url = f"{_external_base_url(request)}/api/auth/github/callback"
    token_body = urllib.parse.urlencode(
        {
            "client_id": gh_id,
            "client_secret": gh_sec,
            "code": code,
            "redirect_uri": callback_url,
        }
    ).encode("utf-8")
    token_req = urllib.request.Request(
        "https://github.com/login/oauth/access_token",
        data=token_body,
        headers={"Accept": "application/json", "User-Agent": "AegisCI/1.0"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(token_req, timeout=10) as resp:
            token_data = json.loads(resp.read().decode("utf-8"))
        access_token = str(token_data.get("access_token") or "")
        if not access_token:
            return RedirectResponse(url="/login?error=github_token_failed", status_code=302)

        gh_user = _github_api_json("https://api.github.com/user", access_token)
        email = str(gh_user.get("email") or "")
        if not email:
            try:
                emails = _github_api_json("https://api.github.com/user/emails", access_token)
                primary = next((e for e in emails if e.get("primary") and e.get("verified")), None)
                any_verified = next((e for e in emails if e.get("verified")), None)
                chosen = primary or any_verified
                if chosen:
                    email = str(chosen.get("email") or "")
            except Exception:
                pass
    except Exception:
        return RedirectResponse(url="/login?error=github_exchange_failed", status_code=302)

    gh_id_val = gh_user.get("id")
    if not gh_id_val:
        return RedirectResponse(url="/login?error=github_user_missing", status_code=302)

    user_id = user_id_for_github_id(gh_id_val)
    name = str(gh_user.get("name") or gh_user.get("login") or "GitHub Developer")
    picture = str(gh_user.get("avatar_url") or "")
    save_user_profile(
        user_id,
        auth_provider="github",
        email=email,
        name=name,
        picture=picture,
    )
    resp = RedirectResponse(url="/", status_code=302)
    resp.delete_cookie(key=GITHUB_OAUTH_STATE_COOKIE, path="/")
    _set_session_cookie(
        resp,
        request,
        {
            "provider": "github",
            "user_id": user_id,
            "email": email,
            "name": name,
            "picture": picture,
            "github_login": str(gh_user.get("login") or ""),
        },
    )
    return resp


def _validate_email_password(email: str, password: str) -> tuple[str, str]:
    norm_email = (email or "").strip().lower()
    if not _EMAIL_RE.fullmatch(norm_email) or len(norm_email) > 254:
        raise HTTPException(status_code=400, detail="Please enter a valid email address.")
    if not password or len(password) < 8 or len(password) > 128:
        raise HTTPException(
            status_code=400,
            detail="Password must be between 8 and 128 characters.",
        )
    return norm_email, password


@app.post("/api/auth/signup")
def auth_email_signup(
    body: EmailSignupRequest,
    request: Request,
    response: Response,
) -> dict[str, Any]:
    norm_email, password = _validate_email_password(body.email, body.password)
    name = (body.name or "").strip()[:80]
    try:
        user = create_email_account(email=norm_email, password=password, name=name)
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    session_payload = {
        "provider": "email",
        "user_id": user["user_id"],
        "email": user["email"],
        "name": user["name"],
        "picture": "",
    }
    _set_session_cookie(response, request, session_payload)
    return {
        "authenticated": True,
        "provider": "email",
        "user_id": user["user_id"],
        "user": session_payload,
    }


@app.post("/api/auth/login")
def auth_email_login(
    body: EmailLoginRequest,
    request: Request,
    response: Response,
) -> dict[str, Any]:
    norm_email = (body.email or "").strip().lower()
    if not _EMAIL_RE.fullmatch(norm_email) or not body.password:
        raise HTTPException(status_code=400, detail="Please enter your email and password.")
    user = authenticate_email_account(email=norm_email, password=body.password)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    session_payload = {
        "provider": "email",
        "user_id": user["user_id"],
        "email": user["email"],
        "name": user["name"],
        "picture": "",
    }
    _set_session_cookie(response, request, session_payload)
    return {
        "authenticated": True,
        "provider": "email",
        "user_id": user["user_id"],
        "user": session_payload,
    }


@app.post("/api/auth/google")
def auth_google_login(
    body: GoogleAuthRequest,
    request: Request,
    response: Response,
) -> dict[str, Any]:
    client_id = _google_client_id()
    if not client_id:
        raise HTTPException(
            status_code=503,
            detail="Google Sign-In is not configured yet (set GOOGLE_CLIENT_ID in .env).",
        )
    if not body.credential or len(body.credential) > 8192:
        raise HTTPException(status_code=400, detail="Missing or invalid Google credential.")

    info = _verify_google_id_token(body.credential, client_id)
    user_id = user_id_for_google_sub(str(info["sub"]))
    email = str(info.get("email") or "")
    name = str(info.get("name") or email or "Google Developer")
    picture = str(info.get("picture") or "")
    save_user_profile(
        user_id,
        auth_provider="google",
        email=email,
        name=name,
        picture=picture,
    )
    session_payload = {
        "provider": "google",
        "user_id": user_id,
        "email": email,
        "name": name,
        "picture": picture,
    }
    _set_session_cookie(response, request, session_payload)
    return {
        "authenticated": True,
        "provider": "google",
        "user_id": user_id,
        "user": session_payload,
    }


@app.post("/api/auth/guest")
def auth_guest_login(
    request: Request,
    response: Response,
    x_aegis_user_id: str | None = Header(default=None, alias="X-Aegis-User-ID"),
) -> dict[str, Any]:
    user_id = ensure_user_id(x_aegis_user_id if is_valid_user_id(x_aegis_user_id) else None)
    session_payload = {"provider": "guest", "user_id": user_id}
    _set_session_cookie(response, request, session_payload)
    return {"authenticated": True, "provider": "guest", "user_id": user_id}


@app.post("/api/auth/logout")
def auth_logout(response: Response) -> dict[str, bool]:
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"ok": True}


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    
    from agent.sandbox_runner import sandbox_runner_mode

    with RUNS_LOCK:
        active_runs = _count_active_runs()
    return {
        "status": "ok",
        "db": db_backend_mode(),
        "storage": storage_backend_mode(),
        
        "runner": sandbox_runner_mode(),

        "active_runs": active_runs,
        "max_concurrent_runs": MAX_CONCURRENT_RUNS,
        "paused": _is_emergency_paused(),
    }


@app.get("/api/memory")
def get_memory() -> dict[str, list[dict[str, Any]]]:
    return {"fixes": list_learned_fixes()}


@app.get("/api/repos/catalog")
def get_repo_catalog() -> dict[str, Any]:
    return {"total": len(HACKATHON_REPO_CATALOG), "repositories": HACKATHON_REPO_CATALOG}


@app.get("/api/benchmarks/github")
def get_github_benchmarks() -> dict[str, Any]:
    return load_github_benchmarks()


@app.get("/api/scenarios")
def list_scenarios() -> dict[str, list[dict[str, Any]]]:
    items = []
    for scenario in SCENARIOS.values():
        preview_rel = scenario["preview_target"]
        target_path = scenario["dir"] / preview_rel
        test_path = scenario["dir"] / scenario["test_file"]
        items.append(
            {
                "id": scenario["id"],
                "title": scenario["title"],
                "description": scenario["description"],
                "target_file": preview_rel,
                "test_file": scenario["test_file"],
                "code_preview": target_path.read_text(encoding="utf-8"),
                "test_preview": test_path.read_text(encoding="utf-8"),
            }
        )
    return {"scenarios": items}


def _snapshot_workspace_inputs(
    body: CreateRunRequest,
    workspace_dir: Path,
    target_file: str,
    test_file: str,
) -> tuple[str, str]:
    """Capture original submitted source and tests cleanly before starting the pipeline."""
    if body.scenario_id == "custom":
        if body.custom_files:
            src_parts: list[str] = []
            test_parts: list[str] = []
            for item in body.custom_files[:40]:
                block = f"# === {item.path} ===\n{item.content}"
                name = Path(item.path).name
                if name.startswith("test_") or name.endswith("_test.py"):
                    test_parts.append(block)
                else:
                    src_parts.append(block)
            return "\n\n".join(src_parts)[:120_000], "\n\n".join(test_parts)[:120_000]
        return body.custom_code or "", body.custom_tests or ""

    orig_code = ""
    orig_tests = ""
    if target_file and (workspace_dir / target_file).is_file():
        orig_code = (workspace_dir / target_file).read_text(encoding="utf-8", errors="replace")
    else:
        src_blocks: list[str] = []
        for path in sorted(workspace_dir.rglob("*.py")):
            if any(part in SKIP_ARCHIVE_PARTS for part in path.parts):
                continue
            rel = path.relative_to(workspace_dir).as_posix()
            name = path.name
            if name.startswith("test_") or name.endswith("_test.py"):
                continue
            src_blocks.append(f"# === {rel} ===\n{path.read_text(encoding='utf-8', errors='replace')[:8000]}")
            if len(src_blocks) >= 8:
                break
        orig_code = "\n\n".join(src_blocks)[:120_000]

    if test_file and (workspace_dir / test_file).is_file():
        orig_tests = (workspace_dir / test_file).read_text(encoding="utf-8", errors="replace")
    else:
        test_blocks: list[str] = []
        for path in sorted(workspace_dir.rglob("*.py")):
            if any(part in SKIP_ARCHIVE_PARTS for part in path.parts):
                continue
            name = path.name
            if not (name.startswith("test_") or name.endswith("_test.py")):
                continue
            rel = path.relative_to(workspace_dir).as_posix()
            test_blocks.append(f"# === {rel} ===\n{path.read_text(encoding='utf-8', errors='replace')[:8000]}")
            if len(test_blocks) >= 6:
                break
        orig_tests = "\n\n".join(test_blocks)[:120_000]

    return orig_code, orig_tests


def _launch_healing_run(
    body: CreateRunRequest,
    request: Request,
    raw_user_id: str | None,
    zip_bytes: bytes | None = None,
    zip_path: Path | None = None,
    strict_zip_path: Path | None = None,
    strict_repo_url: str | None = None,
) -> dict[str, str]:
    if _is_emergency_paused():
        raise HTTPException(
            status_code=503,
            detail="Agent engine temporarily paused for maintenance.",
        )

    _sweep_orphaned_workspaces()
    client_ip = _get_client_ip(request)
    now = time.time()
    user_id = _resolve_tenant_user_id(request, raw_user_id)

    thread_id = secrets.token_hex(16)
    workspace_dir = Path(tempfile.mkdtemp(prefix=f"{WORKSPACE_PREFIX}{thread_id}_"))

    try:
        if strict_zip_path is not None:
            try:
                put_blob_file(
                    f"uploads/{user_id}/{thread_id}.zip",
                    strict_zip_path,
                    content_type="application/zip",
                )
            except Exception:
                pass
            try:
                safe_extract_repo_zip(
                    strict_zip_path,
                    workspace_dir,
                    max_uncompressed_bytes=ZIP_EXTRACT_MAX_BYTES,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            is_safe, reason = validate_workspace_files(workspace_dir)
            if not is_safe:
                raise HTTPException(status_code=400, detail=reason)
            th = hash_test_files(workspace_dir)
            target_file = ""
            test_file = next(iter(th), "") if len(th) == 1 else ""
            auto_hunt = len(th) == 0
        elif strict_repo_url is not None:
            try:
                fast_ok = False
                try:
                    from agent.fast_ingest import fetch_github_sparse_tree
                    fast_res = fetch_github_sparse_tree(strict_repo_url, workspace_dir)
                    fast_ok = bool(fast_res.get("ok"))
                except Exception:
                    fast_ok = False
                if not fast_ok:
                    fetch_github_repo_to_workspace(strict_repo_url, workspace_dir)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            is_safe, reason = validate_workspace_files(workspace_dir)
            if not is_safe:
                raise HTTPException(status_code=400, detail=reason)
            th = hash_test_files(workspace_dir)
            target_file = ""
            test_file = next(iter(th), "") if len(th) == 1 else ""
            auto_hunt = len(th) == 0
        elif zip_path is not None:
            target_file, test_file, auto_hunt = _prepare_zip_path_workspace(
                zip_path, workspace_dir
            )
        elif zip_bytes is not None:
            target_file, test_file, auto_hunt = _prepare_zip_bytes_workspace(
                zip_bytes, workspace_dir
            )
        elif body.scenario_id in ("custom", "zip", "github"):
            target_file, test_file, auto_hunt = _prepare_custom_workspace(
                body, workspace_dir
            )
        else:
            scenario = SCENARIOS.get(body.scenario_id)
            if not scenario:
                raise HTTPException(
                    status_code=404,
                    detail=f"Unknown scenario_id '{body.scenario_id}'.",
                )
            shutil.copytree(scenario["dir"], workspace_dir, dirs_exist_ok=True)
            target_file = scenario["target_file"]
            test_file = scenario["test_file"]
            auto_hunt = False

        orig_code, orig_tests = _snapshot_workspace_inputs(
            body, workspace_dir, target_file, test_file
        )
        repo_py_count = sum(1 for _ in workspace_dir.rglob("*.py"))

        with RUNS_LOCK:
            active_runs = _count_active_runs()
            if active_runs >= MAX_CONCURRENT_RUNS:
                raise HTTPException(
                    status_code=429,
                    detail="Server at capacity (2/2 active runs). Please retry in a few seconds.",
                )

            is_owner_batch = _is_admin_request(request)
            window = RATE_WINDOWS[client_ip]
            cutoff = now - RATE_LIMIT_WINDOW_SECONDS
            while window and window[0] <= cutoff:
                window.popleft()
            if not is_owner_batch and len(window) >= RATE_LIMIT_MAX_RUNS:
                retry_after = max(1, int(window[0] + RATE_LIMIT_WINDOW_SECONDS - now))
                raise HTTPException(
                    status_code=429,
                    detail=(
                        f"Rate limit exceeded (max {RATE_LIMIT_MAX_RUNS} runs per 10 minutes). "
                        f"Please retry in {retry_after} seconds."
                    ),
                )

            debug_id = create_debug_session(
                user_id,
                thread_id=thread_id,
                scenario_id=body.scenario_id,
                original_code=orig_code,
                original_tests=orig_tests,
                status="RUNNING",
            )
            run = RunRecord(
                thread_id=thread_id,
                scenario_id=body.scenario_id,
                workspace_dir=workspace_dir,
                user_id=user_id,
                debug_id=debug_id,
                repo_url=(body.repo_url or "").strip(),
                py_files=repo_py_count,
            )
            RUNS[thread_id] = run
            window.append(now)
    except Exception:
        _cleanup_workspace(workspace_dir)
        raise

    initial_state: AgentState = {
        "repo_dir": str(workspace_dir),
        "user_id": user_id,
        "debug_id": debug_id,
        "research_id": "",
        "research_report": None,
        "target_file": target_file,
        "test_file": test_file,
        "auto_hunt": auto_hunt,
        "install_deps": (
            bool(body.install_deps)
            if body.install_deps is not None
            else (
                is_dep_install_allowed()
                and (
                    body.scenario_id in ("github", "zip")
                    or bool(body.custom_files)
                )
            )
        ),
        "python_executable": "",
        "env_cache_key": "",
        "test_hashes": {},
        "ignored_test_files": [],
        "inspected_files": [],
        "context_files": {},
        "ci_logs": "",
        "triage_report": None,
        "file_contents": "",
        "test_contents": "",
        "current_patch": None,
        "staged_patches": {},
        "staged_explanations": [],
        "solved_test_files": [],
        "diff_text": "",
        "patch_history": [],
        "memory_hits": [],
        "critic_report": None,
        "safety_report": None,
        "test_status": "PENDING",
        "retry_count": 0,
        "approved": None,
        "final_status": "",
        "escalation_reason": "",
        "escalation_tail": "",
        "started_at": time.time(),
        "trace_events": [],
    }

    worker = threading.Thread(
        target=_execute_run,
        args=(run, initial_state),
        daemon=True,
    )
    worker.start()
    return {
        "thread_id": thread_id,
        "user_id": user_id,
        "debug_id": debug_id,
        "research_id": "",
    }


@app.post("/api/runs")
def create_run(
    body: CreateRunRequest,
    request: Request,
    x_aegis_user_id: str | None = Header(default=None, alias="X-Aegis-User-ID"),
) -> dict[str, str]:
    return _launch_healing_run(body, request, x_aegis_user_id)


@app.post("/api/runs/zip")
async def upload_zip_multipart_run(
    request: Request,
    file: UploadFile = File(...),
    install_deps: bool | None = Form(default=None),
    x_aegis_user_id: str | None = Header(default=None, alias="X-Aegis-User-ID"),
) -> dict[str, str]:
    if _is_emergency_paused():
        raise HTTPException(
            status_code=503,
            detail="Agent engine temporarily paused for maintenance.",
        )
    if file.filename and not file.filename.lower().endswith(".zip"):
        raise HTTPException(status_code=400, detail="Please upload a .zip archive.")

    fd, tmp_zip_str = tempfile.mkstemp(prefix="aegis_zip_", suffix=".zip")
    os.close(fd)
    tmp_zip = Path(tmp_zip_str)
    total_bytes = 0
    try:
        with open(tmp_zip, "wb") as out_f:
            while True:
                chunk = await file.read(65536)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > ZIP_UPLOAD_MAX_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"ZIP upload exceeds {ZIP_UPLOAD_MAX_BYTES // (1024 * 1024)} MB limit.",
                    )
                out_f.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Please upload a non-empty .zip archive.")

        return await asyncio.to_thread(
            _launch_healing_run,
            CreateRunRequest(scenario_id="zip", install_deps=install_deps),
            request,
            x_aegis_user_id,
            None,
            None,
            tmp_zip,
            None,
        )
    finally:
        await file.close()
        tmp_zip.unlink(missing_ok=True)


@app.post("/api/runs/repo")
async def create_github_repo_run(
    body: RepoRunRequest,
    request: Request,
    x_aegis_user_id: str | None = Header(default=None, alias="X-Aegis-User-ID"),
) -> dict[str, str]:
    return await asyncio.to_thread(
        _launch_healing_run,
        CreateRunRequest(
            scenario_id="github",
            repo_url=body.repo_url,
            install_deps=body.install_deps,
        ),
        request,
        x_aegis_user_id,
        None,
        None,
        None,
        body.repo_url,
    )


@app.get("/api/self-upgrade/status")
def self_upgrade_status() -> dict[str, Any]:
    return get_self_upgrade_status()


@app.post("/api/tickets")
async def submit_ticket(
    request: Request,
    x_aegis_user_id: str | None = Header(default=None, alias="X-Aegis-User-ID"),
) -> dict[str, Any]:
    user_id = _resolve_tenant_user_id(request, x_aegis_user_id)
    ctype = (request.headers.get("content-type") or "").lower()

    category = "Other"
    demo_worked = "Haven't tried"
    has_pytest_asserts = "Yes"
    description = ""
    thread_id = ""
    failed_stage = ""
    running_files: list[str] = []
    trace_tail = ""
    shot_filename: str | None = None
    shot_bytes: bytes | None = None

    if "multipart/form-data" in ctype or "application/x-www-form-urlencoded" in ctype:
        form = await request.form()
        category = str(form.get("category") or "Other").strip()
        demo_worked = str(form.get("demo_worked") or "Haven't tried").strip()
        has_pytest_asserts = str(form.get("has_pytest_asserts") or "Yes").strip()
        description = str(form.get("description") or "").strip()
        thread_id = str(form.get("thread_id") or "").strip()
        failed_stage = str(form.get("failed_stage") or "").strip()
        trace_tail = str(form.get("trace_tail") or "")
        raw_files = str(form.get("running_files_json") or form.get("running_files") or "").strip()
        if raw_files:
            try:
                parsed_files = json.loads(raw_files)
                if isinstance(parsed_files, list):
                    running_files = [str(x) for x in parsed_files]
            except json.JSONDecodeError:
                running_files = [f.strip() for f in raw_files.split(",") if f.strip()]
        upload = form.get("screenshot")
        if upload is not None and hasattr(upload, "read"):
            shot_filename = getattr(upload, "filename", None) or "screenshot.png"
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = await upload.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_SCREENSHOT_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="Screenshot exceeds 2 MB limit.",
                    )
                chunks.append(chunk)
            await upload.close()
            if chunks:
                shot_bytes = b"".join(chunks)
    else:
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid ticket payload: {exc}") from exc
        category = str(payload.get("category") or "Other").strip()
        demo_worked = str(payload.get("demo_worked") or "Haven't tried").strip()
        has_pytest_asserts = str(payload.get("has_pytest_asserts") or "Yes").strip()
        description = str(payload.get("description") or "").strip()
        thread_id = str(payload.get("thread_id") or "").strip()
        failed_stage = str(payload.get("failed_stage") or "").strip()
        trace_tail = str(payload.get("trace_tail") or "")
        raw_files = payload.get("running_files") or []
        if isinstance(raw_files, list):
            running_files = [str(x) for x in raw_files]
        b64 = str(payload.get("screenshot_base64") or "").strip()
        if b64:
            if "," in b64 and b64.startswith("data:"):
                b64 = b64.split(",", 1)[1]
            try:
                shot_bytes = base64.b64decode(b64, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise HTTPException(status_code=400, detail="Invalid base64 screenshot.") from exc
            if len(shot_bytes) > MAX_SCREENSHOT_BYTES:
                raise HTTPException(status_code=413, detail="Screenshot exceeds 2 MB limit.")
            shot_filename = str(payload.get("screenshot_filename") or "screenshot.png")

    if not description:
        raise HTTPException(status_code=400, detail="Please enter an issue description.")

    try:
        ticket = create_ticket(
            user_id=user_id,
            category=category,
            demo_worked=demo_worked,
            has_pytest_asserts=has_pytest_asserts,
            description=description,
            thread_id=thread_id,
            failed_stage=failed_stage,
            running_files=running_files,
            trace_tail=trace_tail,
            screenshot_filename=shot_filename,
            screenshot_bytes=shot_bytes,
        )
    except ValueError as exc:
        msg = str(exc)
        status_code = 413 if "2 MB" in msg else 400
        raise HTTPException(status_code=status_code, detail=msg) from exc
    return ticket


@app.get("/api/tickets")
def list_tickets(
    request: Request,
    x_aegis_user_id: str | None = Header(default=None, alias="X-Aegis-User-ID"),
) -> dict[str, Any]:
    user_id = _resolve_tenant_user_id(request, x_aegis_user_id)
    return {"user_id": user_id, "tickets": list_user_tickets(user_id)}


@app.get("/api/tickets/{ticket_id}/screenshot")
def get_ticket_screenshot(
    ticket_id: str,
    request: Request,
    x_aegis_user_id: str | None = Header(default=None, alias="X-Aegis-User-ID"),
) -> Response:
    user_id = _resolve_tenant_user_id(request, x_aegis_user_id)
    found = get_ticket_screenshot_blob(user_id, ticket_id)
    if found:
        data, ctype = found
        return Response(content=data, media_type=ctype)
    shot_path = get_ticket_screenshot_path(user_id, ticket_id)
    if shot_path:
        return FileResponse(path=shot_path)
    raise HTTPException(status_code=404, detail="Screenshot not found.")


@app.post("/api/tickets/{ticket_id}/resolve")
def resolve_user_ticket(
    ticket_id: str,
    body: ResolveTicketRequest,
    request: Request,
    x_aegis_user_id: str | None = Header(default=None, alias="X-Aegis-User-ID"),
) -> dict[str, Any]:
    user_id = _resolve_tenant_user_id(request, x_aegis_user_id)
    updated = resolve_ticket(user_id, ticket_id, resolution_note=body.resolution_note)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Unknown ticket '{ticket_id}'.")
    return updated


@app.get("/api/admin/tickets")
def admin_list_tickets(
    request: Request,
    status: str | None = None,
    x_aegis_admin_key: str | None = Header(default=None, alias="X-Aegis-Admin-Key"),
) -> dict[str, Any]:
    _require_admin(request, x_aegis_admin_key=x_aegis_admin_key)
    return list_all_tickets(status_filter=status)


@app.get("/api/admin/tickets/{ticket_id}/screenshot")
def admin_get_ticket_screenshot(
    ticket_id: str,
    request: Request,
    x_aegis_admin_key: str | None = Header(default=None, alias="X-Aegis-Admin-Key"),
) -> Response:
    _require_admin(request, x_aegis_admin_key=x_aegis_admin_key)
    found = get_any_ticket_screenshot_blob(ticket_id)
    if found:
        data, ctype = found
        return Response(content=data, media_type=ctype)
    shot_path = get_any_ticket_screenshot_path(ticket_id)
    if shot_path:
        return FileResponse(path=shot_path)
    raise HTTPException(status_code=404, detail="Screenshot not found.")


@app.post("/api/admin/tickets/{ticket_id}/resolve")
def admin_resolve_any_ticket(
    ticket_id: str,
    body: ResolveTicketRequest,
    request: Request,
    x_aegis_admin_key: str | None = Header(default=None, alias="X-Aegis-Admin-Key"),
) -> dict[str, Any]:
    _require_admin(request, x_aegis_admin_key=x_aegis_admin_key)
    updated = admin_resolve_ticket(ticket_id, resolution_note=body.resolution_note)
    if not updated:
        raise HTTPException(status_code=404, detail=f"Unknown ticket '{ticket_id}'.")
    return updated


@app.post("/api/runs/upload")
async def upload_zip_run(
    request: Request,
    install_deps: bool | None = None,
    x_aegis_user_id: str | None = Header(default=None, alias="X-Aegis-User-ID"),
    x_aegis_install_deps: str | None = Header(default=None, alias="X-Aegis-Install-Deps"),
) -> dict[str, str]:
    if _is_emergency_paused():
        raise HTTPException(
            status_code=503,
            detail="Agent engine temporarily paused for maintenance.",
        )

    content_len = request.headers.get("content-length")
    if content_len and content_len.isdigit() and int(content_len) > MAX_ARCHIVE_BYTES:
        raise HTTPException(
            status_code=400,
            detail=f"Archive exceeds {MAX_ARCHIVE_BYTES // (1024 * 1024)} MB limit.",
        )

    fd, tmp_zip_str = tempfile.mkstemp(prefix="aegis_upload_", suffix=".zip")
    os.close(fd)
    tmp_zip = Path(tmp_zip_str)
    total_bytes = 0
    try:
        with open(tmp_zip, "wb") as out_f:
            async for chunk in request.stream():
                if not chunk:
                    continue
                total_bytes += len(chunk)
                if total_bytes > MAX_ARCHIVE_BYTES:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Archive exceeds {MAX_ARCHIVE_BYTES // (1024 * 1024)} MB limit.",
                    )
                out_f.write(chunk)

        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Please attach a non-empty .zip archive.")

        resolved_install = install_deps
        if resolved_install is None and x_aegis_install_deps is not None:
            resolved_install = x_aegis_install_deps.strip().lower() in ("1", "true", "yes", "on")

        return await asyncio.to_thread(
            _launch_healing_run,
            CreateRunRequest(scenario_id="zip", install_deps=resolved_install),
            request,
            x_aegis_user_id,
            None,
            tmp_zip,
        )
    finally:
        tmp_zip.unlink(missing_ok=True)


@app.post("/api/webhooks/github", status_code=202)
async def github_webhook(
    request: Request,
    x_aegis_user_id: str | None = Header(default=None, alias="X-Aegis-User-ID"),
    x_hub_signature_256: str | None = Header(default=None, alias="X-Hub-Signature-256"),
) -> dict[str, str]:
    raw_body = await request.body()
    secret = os.getenv("GITHUB_WEBHOOK_SECRET", "").strip()
    if secret:
        expected_sig = "sha256=" + hmac.new(
            secret.encode("utf-8"), raw_body, hashlib.sha256
        ).hexdigest()
        if not x_hub_signature_256 or not hmac.compare_digest(expected_sig, x_hub_signature_256):
            raise HTTPException(status_code=401, detail="Invalid GitHub webhook signature.")

    try:
        payload = json.loads(raw_body.decode("utf-8") or "{}")
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON webhook payload: {exc}") from exc

    repo_url = (
        (payload.get("repository") or {}).get("html_url")
        or (payload.get("repository") or {}).get("url")
        or payload.get("repo_url")
        or ""
    ).strip()
    if not repo_url:
        raise HTTPException(
            status_code=400,
            detail="Webhook payload must contain repository.html_url or repo_url.",
        )

    ref = str(payload.get("ref") or "")
    if ref.startswith("refs/heads/") and "/tree/" not in repo_url:
        branch = ref[len("refs/heads/") :]
        if re.fullmatch(r"[A-Za-z0-9_.-]+", branch):
            repo_url = f"{repo_url.rstrip('/')}/tree/{branch}"

    return _launch_healing_run(
        CreateRunRequest(scenario_id="github", repo_url=repo_url),
        request,
        x_aegis_user_id,
    )


@app.get("/api/history")
def get_user_history(
    request: Request,
    x_aegis_user_id: str | None = Header(default=None, alias="X-Aegis-User-ID"),
) -> dict[str, Any]:
    user_id = _resolve_tenant_user_id(request, x_aegis_user_id)
    sessions = list_user_sessions(user_id, limit=25)
    return {"user_id": user_id, "sessions": sessions}


@app.delete("/api/history")
def delete_user_history(
    request: Request,
    x_aegis_user_id: str | None = Header(default=None, alias="X-Aegis-User-ID"),
) -> dict[str, Any]:
    user_id = _resolve_tenant_user_id(request, x_aegis_user_id, strict_existing=True)
    if not user_id:
        return {"deleted_count": 0, "user_id": ""}
    deleted_count = clear_user_history(user_id)
    return {"deleted_count": deleted_count, "user_id": user_id}


@app.get("/api/debug/{debug_id}")
def get_user_debug_session(
    debug_id: str,
    request: Request,
    x_aegis_user_id: str | None = Header(default=None, alias="X-Aegis-User-ID"),
) -> dict[str, Any]:
    user_id = _resolve_tenant_user_id(request, x_aegis_user_id, strict_existing=True)
    if not user_id:
        raise HTTPException(status_code=404, detail="Debug session not found.")
    detail = get_debug_detail(user_id, debug_id)
    if not detail:
        raise HTTPException(status_code=404, detail="Debug session not found.")
    return detail


@app.delete("/api/debug/{debug_id}")
def delete_user_debug_session(
    debug_id: str,
    request: Request,
    x_aegis_user_id: str | None = Header(default=None, alias="X-Aegis-User-ID"),
) -> dict[str, Any]:
    user_id = _resolve_tenant_user_id(request, x_aegis_user_id, strict_existing=True)
    if not user_id:
        raise HTTPException(status_code=404, detail="Debug session not found.")
    deleted = delete_debug_session(user_id, debug_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Debug session not found.")
    return {"deleted": True, "debug_id": debug_id, "user_id": user_id}


@app.get("/api/runs/{thread_id}/stream")
async def stream_run(thread_id: str) -> StreamingResponse:
    with RUNS_LOCK:
        run = RUNS.get(thread_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Unknown thread_id '{thread_id}'.")

    async def event_generator():
        index = 0
        while True:
            event, signal = await asyncio.to_thread(_wait_next_event, run, index)
            if signal == "DONE":
                break
            if signal == "KEEPALIVE":
                yield ": keepalive\n\n"
                continue
            index += 1
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/runs/{thread_id}/decision")
def submit_decision(thread_id: str, body: DecisionRequest) -> dict[str, str]:
    with RUNS_LOCK:
        run = RUNS.get(thread_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Unknown thread_id '{thread_id}'.")

    with run.condition:
        if run.status != "PAUSED_FOR_APPROVAL":
            raise HTTPException(
                status_code=409,
                detail=f"Run '{thread_id}' is not paused for approval (status={run.status}).",
            )
        run.status = "RUNNING"

    worker = threading.Thread(
        target=_execute_run,
        args=(run, Command(resume=body.decision)),
        daemon=True,
    )
    worker.start()
    return {"thread_id": thread_id, "decision": body.decision, "status": "RESUMING"}


def _build_delivery_receipt(thread_id: str, run: RunRecord, state: dict[str, Any]) -> dict[str, Any]:
    patch = state.get("current_patch") or {}
    staged = dict(state.get("staged_patches") or {})
    if not staged and state.get("target_file") and patch.get("fixed_code"):
        staged = {str(state["target_file"]): str(patch["fixed_code"])}
    files_patched = sorted(staged.keys()) if staged else ([str(state.get("target_file"))] if state.get("target_file") else [])
    safety = state.get("safety_report") or {}
    unified_diff = state.get("diff_text") or ""
    critic_score = safety.get("confidence_score")
    sha256_verified = bool(state.get("test_hashes")) and safety.get("test_integrity", "VERIFIED") == "VERIFIED"

    learned_pattern_id = ""
    try:
        learned_pattern_id = upsert_learned_pattern(
            source_type="approved_patch",
            error_signature=str((state.get("triage_report") or {}).get("error_type") or "VerifiedFix"),
            ast_pattern=", ".join(files_patched) or "solution.py",
            root_cause=str((state.get("research_report") or {}).get("root_cause") or patch.get("explanation") or "Approved verified patch"),
            verified_diff=unified_diff[:4000],
        )
    except Exception:
        learned_pattern_id = ""

    healed_blob = (
        "\n\n".join(f"# === {rel} ===\n{code}" for rel, code in sorted(staged.items()))
        if len(staged) > 1
        else (next(iter(staged.values())) if staged else str(patch.get("fixed_code") or ""))
    )
    artifact_zip_key = ""
    presigned_zip_url = ""
    effective_uid = run.user_id or state.get("user_id") or "usr_0000000000000000"
    effective_did = run.debug_id or state.get("debug_id") or f"dbg_{thread_id[:12]}"
    if staged:
        try:
            zbuf = io.BytesIO()
            with zipfile.ZipFile(zbuf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for rel, code in sorted(staged.items()):
                    zf.writestr(rel, code)
            artifact_zip_key = put_blob(
                f"artifacts/{effective_uid}/{effective_did}/patched.zip",
                zbuf.getvalue(),
                content_type="application/zip",
            )
            if storage_backend_mode() == "r2":
                presigned_zip_url = get_download_url(
                    artifact_zip_key,
                    expires_in=300,
                    fallback_path=f"/api/runs/{thread_id}/download/zip",
                )
        except Exception:
            artifact_zip_key = ""

    if run.user_id and run.debug_id:
        try:
            update_debug_result(
                run.user_id,
                run.debug_id,
                healed_code=healed_blob,
                healed_files=staged,
                unified_diff=unified_diff,
                status="APPLIED",
                test_integrity=safety.get("test_integrity"),
                confidence_score=critic_score,
                artifact_zip_key=artifact_zip_key,
            )
        except Exception:
            pass
    try:
        delete_checkpoint(thread_id)
    except Exception:
        pass

    receipt = {
        "status": "APPLIED",
        "thread_id": thread_id,
        "debug_id": effective_did,
        "research_id": run.research_id or state.get("research_id", ""),
        "files_patched": files_patched,
        "sha256_verified": sha256_verified,
        "critic_score": critic_score,
        "learned_pattern_id": learned_pattern_id,
        "artifact_zip_key": artifact_zip_key,
        "healed_files": staged,
        "unified_diff": unified_diff,
        "downloads": {
            "patch_url": f"/api/runs/{thread_id}/download/patch",
            "zip_url": f"/api/runs/{thread_id}/download/zip",
            "report_url": f"/api/runs/{thread_id}/download/report",
            **({"presigned_zip_url": presigned_zip_url} if presigned_zip_url else {}),
        },
    }
    APPLIED_RECEIPTS[thread_id] = receipt
    return receipt


def _hydrate_run_from_checkpoint(thread_id: str) -> tuple[RunRecord, dict[str, Any]]:
    with RUNS_LOCK:
        run = RUNS.get(thread_id)
    if run:
        return run, {}
    ckpt = load_checkpoint(thread_id)
    if ckpt and isinstance(ckpt.get("state"), dict) and ckpt["state"]:
        vals = dict(ckpt["state"])
        ws = Path(vals.get("repo_dir") or tempfile.mkdtemp(prefix=WORKSPACE_PREFIX))
        ws.mkdir(parents=True, exist_ok=True)
        for rel, code in (vals.get("staged_patches") or {}).items():
            target_p = (ws / str(rel)).resolve()
            if target_p.is_relative_to(ws.resolve()):
                target_p.parent.mkdir(parents=True, exist_ok=True)
                target_p.write_text(str(code), encoding="utf-8")
        hydrated = RunRecord(
            thread_id=thread_id,
            scenario_id=str(vals.get("scenario_id") or "custom"),
            workspace_dir=ws,
            user_id=str(ckpt.get("user_id") or vals.get("user_id") or ""),
            debug_id=str(vals.get("debug_id") or ""),
            research_id=str(vals.get("research_id") or ""),
            status=str(ckpt.get("status") or "PAUSED_FOR_APPROVAL"),
        )
        with RUNS_LOCK:
            RUNS[thread_id] = hydrated
        return hydrated, vals
    try:
        with open_compiled_graph() as graph:
            snap = graph.get_state({"configurable": {"thread_id": thread_id}})
            vals = dict(getattr(snap, "values", None) or {})
            if vals:
                ws = Path(vals.get("repo_dir") or tempfile.mkdtemp(prefix=WORKSPACE_PREFIX))
                ws.mkdir(parents=True, exist_ok=True)
                hydrated = RunRecord(
                    thread_id=thread_id,
                    scenario_id=str(vals.get("scenario_id") or "custom"),
                    workspace_dir=ws,
                    user_id=str(vals.get("user_id") or ""),
                    debug_id=str(vals.get("debug_id") or ""),
                    research_id=str(vals.get("research_id") or ""),
                    status="PAUSED_FOR_APPROVAL" if getattr(snap, "next", None) else "COMPLETED",
                )
                with RUNS_LOCK:
                    RUNS[thread_id] = hydrated
                return hydrated, vals
    except Exception:
        pass
    raise HTTPException(status_code=404, detail=f"Run '{thread_id}' not found or expired.")


@app.post("/api/runs/{thread_id}/approve")
def approve_and_apply_run(
    thread_id: str,
    request: Request,
    x_aegis_user_id: str | None = Header(default=None, alias="X-Aegis-User-ID"),
) -> dict[str, Any]:
    if thread_id in APPLIED_RECEIPTS:
        return APPLIED_RECEIPTS[thread_id]

    run, hydrated_state = _hydrate_run_from_checkpoint(thread_id)
    if x_aegis_user_id and not run.user_id:
        run.user_id = _resolve_tenant_user_id(request, x_aegis_user_id)

    with run.condition:
        if run.status == "COMPLETED" and thread_id in APPLIED_RECEIPTS:
            return APPLIED_RECEIPTS[thread_id]
        if run.status not in ("PAUSED_FOR_APPROVAL", "COMPLETED"):
            raise HTTPException(
                status_code=409,
                detail=f"Run '{thread_id}' is not awaiting approval (status={run.status}).",
            )
        run.status = "RUNNING"

    config = {"configurable": {"thread_id": thread_id}}
    final_state: dict[str, Any] = dict(hydrated_state)
    resumed = False
    try:
        with open_compiled_graph() as graph:
            snap = graph.get_state(config)
            if getattr(snap, "next", None):
                def _on_upd(evt: dict[str, Any]) -> None:
                    if evt.get("state"):
                        final_state.clear()
                        final_state.update(evt["state"])
                graph.invoke(Command(resume="approve"), config=config, on_update=_on_upd)
                resumed = True
    except Exception as exc:
        if not hydrated_state:
            with run.condition:
                run.status = "ERROR"
            raise HTTPException(status_code=500, detail=f"Failed to apply approved patch: {exc}") from exc

    if not resumed and not hydrated_state:
        with run.condition:
            run.status = "ERROR"
        raise HTTPException(status_code=410, detail=f"Checkpoint expired for '{thread_id}'.")

    with run.condition:
        run.status = "COMPLETED"
        run.condition.notify_all()
    return _build_delivery_receipt(thread_id, run, final_state)


@app.post("/api/runs/{thread_id}/reject")
def reject_run(thread_id: str) -> dict[str, Any]:
    run, hydrated_state = _hydrate_run_from_checkpoint(thread_id)
    with run.condition:
        if run.status != "PAUSED_FOR_APPROVAL":
            raise HTTPException(
                status_code=409,
                detail=f"Run '{thread_id}' is not awaiting approval (status={run.status}).",
            )
        run.status = "RUNNING"

    config = {"configurable": {"thread_id": thread_id}}
    final_state: dict[str, Any] = dict(hydrated_state)
    try:
        with open_compiled_graph() as graph:
            def _on_upd(evt: dict[str, Any]) -> None:
                if evt.get("state"):
                    final_state.clear()
                    final_state.update(evt["state"])
            graph.invoke(Command(resume="reject"), config=config, on_update=_on_upd)
    except Exception as exc:
        with run.condition:
            run.status = "ERROR"
        raise HTTPException(status_code=500, detail=f"Failed to reject patch: {exc}") from exc

    final_status = str(final_state.get("final_status") or "REJECTED_BY_HUMAN")
    if run.user_id and run.debug_id:
        try:
            safety = final_state.get("safety_report") or {}
            update_debug_result(
                run.user_id,
                run.debug_id,
                unified_diff=final_state.get("diff_text", ""),
                status=final_status,
                test_integrity=safety.get("test_integrity"),
                confidence_score=safety.get("confidence_score"),
            )
        except Exception:
            pass

    with run.condition:
        run.status = "ESCALATED"
        run.events.append(_make_snapshot(run, final_state))
        run.condition.notify_all()
    return {
        "thread_id": thread_id,
        "status": "REJECTED",
        "final_status": final_status,
        "escalation_reason": final_state.get("escalation_reason") or "Escalated: patch rejected by human reviewer",
    }


@app.get("/api/runs/{thread_id}/download/patch")
def download_applied_patch(thread_id: str) -> Response:
    receipt = APPLIED_RECEIPTS.get(thread_id)
    if not receipt:
        raise HTTPException(status_code=404, detail=f"No applied patch receipt found for '{thread_id}'.")
    return Response(
        content=receipt.get("unified_diff") or "",
        media_type="text/plain; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="aegis_{thread_id[:8]}.patch"'},
    )


@app.get("/api/runs/{thread_id}/download/zip")
def download_applied_zip(thread_id: str) -> Response:
    receipt = APPLIED_RECEIPTS.get(thread_id)
    if not receipt:
        raise HTTPException(status_code=404, detail=f"No applied ZIP receipt found for '{thread_id}'.")
    art_key = str(receipt.get("artifact_zip_key") or "")
    if art_key:
        blob = get_blob(art_key)
        if blob:
            return Response(
                content=blob,
                media_type="application/zip",
                headers={"Content-Disposition": f'attachment; filename="aegis_{thread_id[:8]}_healed.zip"'},
            )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel, code in sorted((receipt.get("healed_files") or {}).items()):
            zf.writestr(rel, code)
    return Response(
        content=buf.getvalue(),
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="aegis_{thread_id[:8]}_healed.zip"'},
    )


@app.get("/api/runs/{thread_id}/download/report")
def download_applied_report(thread_id: str) -> Response:
    receipt = APPLIED_RECEIPTS.get(thread_id)
    if not receipt:
        raise HTTPException(status_code=404, detail=f"No applied report found for '{thread_id}'.")
    return Response(
        content=json.dumps(receipt, indent=2),
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="aegis_{thread_id[:8]}_report.json"'},
    )


@app.post("/api/runs/{thread_id}/cancel")
def cancel_run(thread_id: str) -> dict[str, str]:
    with RUNS_LOCK:
        run = RUNS.get(thread_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Unknown thread_id '{thread_id}'.")

    with run.condition:
        if run.status in ("COMPLETED", "ESCALATED", "ERROR", "CANCELLED"):
            return {"thread_id": thread_id, "status": run.status}
        if run.status == "RUNNING":
            raise HTTPException(
                status_code=409,
                detail="Cannot cancel while a node is actively executing; wait for pause or completion.",
            )
        run.status = "CANCELLED"
        run.condition.notify_all()

    update_debug_result(run.user_id, run.debug_id, status="CANCELLED")
    _cleanup_workspace(run.workspace_dir)
    return {"thread_id": thread_id, "status": "CANCELLED"}


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port, proxy_headers=True)
