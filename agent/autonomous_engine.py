from __future__ import annotations

import ast
import difflib
import fnmatch
import hashlib
import json
import os
import re
import shlex
import shutil
import site
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from agent.env_manager import is_dep_install_allowed, resolve_base_python
from agent.llm_router import LLMRouter, ToolDef
from agent.sandbox_guard import validate_custom_code
from agent.state import AgentState
from agent.tools import SKIP_DIRS, hash_test_files, is_test_file

MAX_TURNS = int(os.getenv("AEGIS_SWE_MAX_TURNS", "18"))
MAX_WALL_TIME_SEC = float(os.getenv("AEGIS_SWE_MAX_WALL_TIME_SEC", "180"))
MAX_SHELL_TIMEOUT_SEC = 45
MAX_SHELL_OUTPUT_CHARS = 4000
MAX_TREE_FILE_BYTES = 5 * 1024 * 1024
MAX_READ_WINDOW_LINES = 200
REPRO_TEST_FILENAME = "test_aegis_repro.py"

_STRIPPED_SECRET_ENV_KEYS = {
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENAI_API_KEY",
    "OPENROUTER_API_KEY",
    "ANTHROPIC_API_KEY",
    "GITHUB_CLIENT_SECRET",
    "GITHUB_WEBHOOK_SECRET",
    "SESSION_SECRET",
    "DATABASE_URL",
    "R2_SECRET_ACCESS_KEY",
    "R2_ACCESS_KEY_ID",
}

_FORBIDDEN_SHELL_TOKENS = (";", "&&", "||", "|", "`", "$(", ">", "<", "\n", "\r")

_BLOCKED_COMMANDS = {
    "rm", "rmdir", "del", "erase", "rd", "format", "mkfs", "dd",
    "curl", "wget", "nc", "ncat", "netcat", "ssh", "scp", "sftp", "ftp", "telnet",
    "powershell", "pwsh", "cmd", "bash", "sh", "zsh", "fish",
    "env", "printenv", "set", "export", "whoami", "id", "uname",
    "chmod", "chown", "sudo", "su", "kill", "pkill", "taskkill",
}

_DISALLOWED_PIP_PREFIXES = (
    "-e", "--editable", "--no-binary", "http://", "https://", "git+", "file:", "ssh://",
)

SWE_SYSTEM_PROMPT = """You are AegisCI Autonomous SWE, a frontier software engineering agent repairing failing Python repositories inside an isolated sandbox.

You have EXACTLY 6 tools:
1. list_tree(path=".", max_depth=3) — inspect repository layout.
2. grep_search(pattern, glob="*.py") — regex search across files.
3. read_file(path, start_line=1, end_line=150) — read bounded line-numbered slices of a file.
4. edit_file(path, old_str, new_str) — surgical search-and-replace edit on source files (locked test files CANNOT be edited; syntax is verified immediately via ast.parse).
5. run_shell(command, timeout=45) — run pytest, python -m compileall, or wheel-only `pip install --only-binary=:all: <pkg>` inside the isolated venv.
6. submit_fix(root_cause, files_changed, verification_command) — submit your verified fix for independent outer-shell SHA-256 + pytest verification.

Operating Rules:
- Start by exploring the repo (`list_tree`) and running `pytest` via `run_shell` to observe the real failure.
- SPEED & BATCHING: You may emit multiple independent tool calls in a SINGLE turn and all will execute in order. Always batch independent calls together: (a) run `list_tree` and `run_shell("python -m pytest -q")` together on turn 1, (b) batch multiple `read_file` calls for all implicated files in one turn, and (c) batch multiple independent `edit_file` fixes before re-running `pytest`.
- WORKING DIRECTORY: Your shell is already inside the repository root — run `python -m pytest` directly (NEVER prefix with `cd /workspace &&`).
- MULTI-BUG REPOS: After a single `pytest` run reveals multiple failing tests/modules, patch all clear bugs in batched `edit_file` calls before re-running `pytest`.
- If pytest fails with `ModuleNotFoundError` for a missing third-party package, install its wheel via `run_shell("pip install --only-binary=:all: <package>")` and re-run `pytest`.
- Read only the relevant line slices of files before editing. Make minimal, surgical edits using `edit_file` — NEVER rewrite or truncate unrelated functions.
- NEVER attempt to modify locked test files (`test_*.py`, `*_test.py`). Only if the repository has ZERO existing tests may you create `test_aegis_repro.py` to reproduce and verify the bug.
- Always re-run `pytest` via `run_shell` after editing to confirm exit code 0 before calling `submit_fix`.
- When calling `submit_fix`, provide a concise `root_cause`, exact list of `files_changed`, and the `verification_command` (e.g. `pytest -q`).
"""

SWE_TOOL_DEFS: list[ToolDef] = [
    ToolDef(
        name="list_tree",
        description="Return a clean file tree of the repository (ignores .git, __pycache__, .venv, >5MB fixtures).",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative directory path (default '.')"},
                "max_depth": {"type": "integer", "description": "Maximum directory depth (1-6, default 3)"},
            },
            "required": [],
        },
    ),
    ToolDef(
        name="grep_search",
        description="Regex search across repository files returning file:line: snippet.",
        parameters={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regular expression pattern to search for"},
                "glob": {"type": "string", "description": "Filename glob filter (default '*.py')"},
            },
            "required": ["pattern"],
        },
    ),
    ToolDef(
        name="read_file",
        description="Read a bounded, line-numbered slice of a file (max 200 lines per call).",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file path inside workspace"},
                "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                "end_line": {"type": "integer", "description": "1-based end line inclusive (default 150)"},
            },
            "required": ["path"],
        },
    ),
    ToolDef(
        name="edit_file",
        description=(
            "Apply a surgical search-and-replace edit to a source file. Rejects locked test files, "
            "verifies ast.parse() syntax immediately, and auto-reverts on SyntaxError."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file path inside workspace"},
                "old_str": {"type": "string", "description": "Exact unique snippet to replace"},
                "new_str": {"type": "string", "description": "Replacement snippet"},
            },
            "required": ["path", "old_str", "new_str"],
        },
    ),
    ToolDef(
        name="run_shell",
        description=(
            "Run a safe command inside the isolated workspace venv: pytest, python -m pytest, "
            "python -m compileall, or pip install --only-binary=:all: <pkg>. Output capped to last 4,000 chars."
        ),
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Command to execute"},
                "timeout": {"type": "integer", "description": "Timeout in seconds (max 45, default 45)"},
            },
            "required": ["command"],
        },
    ),
    ToolDef(
        name="submit_fix",
        description="Signal that the fix is complete so the outer shell runs independent SHA-256 and pytest verification.",
        parameters={
            "type": "object",
            "properties": {
                "root_cause": {"type": "string", "description": "Concise root cause explanation"},
                "files_changed": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Relative paths of modified source files",
                },
                "verification_command": {
                    "type": "string",
                    "description": "Pytest verification command (e.g. 'pytest -q')",
                },
            },
            "required": ["root_cause", "files_changed", "verification_command"],
        },
    ),
]


def _venv_python_path(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _discover_pythonpath_entries(repo_dir: Path) -> list[str]:
    """Collect workspace root, src/, and nested libs/*/ package roots for PYTHONPATH."""
    entries: list[str] = [str(repo_dir)]
    for candidate_name in ("src", "app", "backend", "lib", "source"):
        cand = repo_dir / candidate_name
        if cand.is_dir():
            entries.append(str(cand))
    libs_dir = repo_dir / "libs"
    if libs_dir.is_dir():
        entries.append(str(libs_dir))
        for child in sorted(libs_dir.iterdir()):
            if child.is_dir() and child.name not in SKIP_DIRS:
                entries.append(str(child))
                if (child / "src").is_dir():
                    entries.append(str(child / "src"))
    return entries


def _snapshot_workspace(repo_dir: Path) -> dict[str, bytes]:
    """Capture an immutable Turn-0 byte snapshot of workspace text/source files (<=5MB)."""
    snap: dict[str, bytes] = {}
    root = repo_dir.resolve()
    for path in sorted(root.rglob("*")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if not path.is_file():
            continue
        try:
            if path.stat().st_size > MAX_TREE_FILE_BYTES:
                continue
            rel = path.relative_to(root).as_posix()
            snap[rel] = path.read_bytes()
        except OSError:
            continue
    return snap


def _build_unified_diff(
    snapshot: dict[str, bytes],
    current_files: dict[str, str],
) -> str:
    """Compute a standard unified diff across all changed source files."""
    chunks: list[str] = []
    for rel in sorted(current_files):
        old_bytes = snapshot.get(rel, b"")
        old_text = old_bytes.decode("utf-8-sig", errors="replace").replace("\r\n", "\n")
        new_text = current_files[rel].replace("\r\n", "\n")
        if old_text == new_text:
            continue
        diff_lines = list(
            difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
            )
        )
        if diff_lines:
            chunks.append("".join(diff_lines))
    return "\n".join(chunks).strip()


def validate_and_build_shell_cmd(
    command: str,
    venv_python: str,
    *,
    allow_pip: bool = True,
) -> tuple[bool, list[str], str]:
    """Validate an agent shell command and translate it to a safe argv list (no shell=True)."""
    raw = (command or "").strip()
    if not raw:
        return False, [], "Command cannot be empty."

    for tok in _FORBIDDEN_SHELL_TOKENS:
        if tok in raw:
            return (
                False,
                [],
                f"Blocked shell metacharacter '{tok}'. Run a single command without chaining or redirection.",
            )

    try:
        tokens = shlex.split(raw, posix=True)
    except ValueError as exc:
        return False, [], f"Invalid command syntax: {exc}"

    if not tokens:
        return False, [], "Command cannot be empty."

    head = Path(tokens[0]).name.lower()
    if head.endswith(".exe"):
        head = head[:-4]

    if head in _BLOCKED_COMMANDS:
        return False, [], f"Blocked command '{tokens[0]}' is not permitted in the AegisCI sandbox."

    # 1. pytest ...
    if head == "pytest":
        return True, [venv_python, "-m", "pytest", *tokens[1:]], "OK"

    # 2. pip install ...
    if head in ("pip", "pip3"):
        return _validate_pip_args(tokens[1:], venv_python, allow_pip=allow_pip)

    # 3. python -m <pytest|compileall|py_compile|pip> ...
    if head in ("python", "python3", "py"):
        if len(tokens) >= 3 and tokens[1] == "-m":
            mod = tokens[2].lower()
            if mod == "pytest":
                return True, [venv_python, "-m", "pytest", *tokens[3:]], "OK"
            if mod in ("compileall", "py_compile"):
                return True, [venv_python, "-m", mod, *tokens[3:]], "OK"
            if mod == "pip":
                return _validate_pip_args(tokens[3:], venv_python, allow_pip=allow_pip)
        return (
            False,
            [],
            "Only `pytest`, `python -m pytest`, `python -m compileall`, `python -m py_compile`, "
            "and `pip install --only-binary=:all: <pkg>` are allowed.",
        )

    return (
        False,
        [],
        f"Command '{tokens[0]}' is not in the sandbox allowlist "
        "(allowed: pytest, python -m pytest, python -m compileall, pip install --only-binary=:all:).",
    )


def _validate_pip_args(
    args: list[str],
    venv_python: str,
    *,
    allow_pip: bool,
) -> tuple[bool, list[str], str]:
    if not allow_pip:
        return (
            False,
            [],
            "Dependency installation via pip is disabled (ALLOW_DEP_INSTALL=false).",
        )
    if not args or args[0].lower() != "install":
        return False, [], "Only `pip install --only-binary=:all: <pkg>` is allowed."

    pkg_args: list[str] = []
    has_only_binary = False
    for tok in args[1:]:
        low = tok.lower()
        if any(low.startswith(pref) for pref in _DISALLOWED_PIP_PREFIXES):
            return False, [], f"Disallowed pip option or source '{tok}' (PyPI binary wheels only)."
        if ".." in tok or tok.startswith(("/", "\\")):
            return False, [], f"Local path pip argument '{tok}' is blocked."
        if low.startswith("--only-binary"):
            has_only_binary = True
            pkg_args.append("--only-binary=:all:")
            continue
        pkg_args.append(tok)

    if not any(not a.startswith("-") for a in pkg_args):
        return False, [], "Specify at least one PyPI package name to install."

    cmd = [
        venv_python,
        "-m",
        "pip",
        "install",
        "--disable-pip-version-check",
        "--no-input",
    ]
    if not has_only_binary:
        cmd.append("--only-binary=:all:")
    cmd.extend(pkg_args)
    return True, cmd, "OK"


class IsolatedWorkspaceSandbox:
    """Immutable outer-shell sandbox holding Turn-0 snapshot, SHA-256 test hashes, and per-run venv."""

    def __init__(
        self,
        repo_dir: str | Path,
        *,
        custom_single_file: bool = False,
        allow_dep_install: bool | None = None,
        existing_venv_python: str | None = None,
    ) -> None:
        self.repo_dir = Path(repo_dir).resolve()
        self.custom_single_file = custom_single_file
        self.allow_dep_install = (
            is_dep_install_allowed() if allow_dep_install is None else bool(allow_dep_install)
        )
        self.snapshot_files: dict[str, bytes] = _snapshot_workspace(self.repo_dir)
        self.locked_test_hashes: dict[str, str] = hash_test_files(self.repo_dir)
        self.has_preexisting_tests: bool = bool(self.locked_test_hashes)
        self.inspected_files: list[str] = []
        self.edited_files: list[str] = []
        self.last_command_output: str = ""
        self._modal_session: Any = None

        self._owns_venv = False
        self.venv_dir: Path | None = None
        if existing_venv_python and Path(existing_venv_python).is_file():
            self.venv_python = str(existing_venv_python)
        else:
            self.venv_dir, self.venv_python = self._provision_isolated_venv()
            self._owns_venv = self.venv_dir is not None

    def close(self) -> None:
        if getattr(self, "_modal_session", None) is not None:
            try:
                self._modal_session.close()
            except Exception:
                pass
            self._modal_session = None

    def _provision_isolated_venv(self) -> tuple[Path | None, str]:
        base_py, _ = resolve_base_python()
        venv_dir = Path(tempfile.mkdtemp(prefix="aegis_swe_venv_"))
        try:
            proc = subprocess.run(
                [base_py, "-m", "venv", "--system-site-packages", str(venv_dir)],
                capture_output=True,
                text=True,
                timeout=60,
                env=self._base_sanitized_env(),
            )
            venv_py = _venv_python_path(venv_dir)
            if proc.returncode == 0 and venv_py.is_file():
                # When AegisCI runs inside a parent virtualenv (e.g. .venv),
                # `--system-site-packages` inherits the base interpreter rather than
                # the parent venv's site-packages. Link the parent venv's site-packages
                # read-only via a .pth file so pytest is immediately available while
                # newly installed wheels remain isolated inside venv_dir.
                if sys.prefix != sys.base_prefix and Path(base_py).resolve() == Path(sys.executable).resolve():
                    parent_sites = [
                        p for p in site.getsitepackages()
                        if Path(p).is_dir() and "site-packages" in p.lower()
                    ]
                    if parent_sites:
                        if os.name == "nt":
                            child_site = venv_dir / "Lib" / "site-packages"
                        else:
                            child_sites = list((venv_dir / "lib").glob("python*/site-packages"))
                            child_site = child_sites[0] if child_sites else venv_dir / "lib" / "site-packages"
                        if child_site.is_dir():
                            (child_site / "_aegis_parent_venv.pth").write_text(
                                "\n".join(parent_sites) + "\n", encoding="utf-8"
                            )
                return venv_dir, str(venv_py)
        except Exception:
            pass
        shutil.rmtree(venv_dir, ignore_errors=True)
        return None, base_py

    def cleanup_venv(self) -> None:
        if self._owns_venv and self.venv_dir and self.venv_dir.exists():
            shutil.rmtree(self.venv_dir, ignore_errors=True)
            self._owns_venv = False

    def _base_sanitized_env(self) -> dict[str, str]:
        return {
            k: v
            for k, v in os.environ.items()
            if k not in _STRIPPED_SECRET_ENV_KEYS
        }

    def sanitized_env(self) -> dict[str, str]:
        env = self._base_sanitized_env()
        py_entries = _discover_pythonpath_entries(self.repo_dir)
        existing_pp = env.get("PYTHONPATH", "").strip()
        if existing_pp:
            py_entries.append(existing_pp)
        env["PYTHONPATH"] = os.pathsep.join(py_entries)
        env["PYTHONUTF8"] = "1"
        env["PIP_DISABLE_PIP_VERSION_CHECK"] = "1"
        return env

    def _resolve_safe(self, rel_path: str) -> tuple[Path, str]:
        cleaned = (rel_path or "").strip().replace("\\", "/")
        if not cleaned:
            cleaned = "."
        candidate = (self.repo_dir / cleaned).resolve()
        if not candidate.is_relative_to(self.repo_dir):
            raise ValueError(f"Path traversal blocked: '{rel_path}' escapes workspace.")
        rel_norm = candidate.relative_to(self.repo_dir).as_posix()
        return candidate, rel_norm

    def _record_inspected(self, rel_path: str) -> None:
        if rel_path and rel_path not in self.inspected_files:
            self.inspected_files.append(rel_path)

    # ------------------------------------------------------------------
    # Tool 1: list_tree
    # ------------------------------------------------------------------
    def tool_list_tree(self, path: str = ".", max_depth: int = 3) -> str:
        target, rel_root = self._resolve_safe(path)
        if not target.exists():
            return f"ERROR: Directory not found: '{path}'"
        if target.is_file():
            return rel_root
        depth_limit = max(1, min(6, int(max_depth or 3)))
        lines: list[str] = [f"{rel_root}/" if rel_root != "." else "./"]
        count = 0
        max_entries = 250

        def _walk(curr: Path, depth: int, prefix: str) -> None:
            nonlocal count
            if depth > depth_limit or count >= max_entries:
                return
            try:
                children = sorted(
                    curr.iterdir(),
                    key=lambda p: (not p.is_dir(), p.name.lower()),
                )
            except OSError:
                return
            for child in children:
                if count >= max_entries:
                    lines.append(f"{prefix}... (truncated at {max_entries} entries)")
                    return
                if child.name in SKIP_DIRS:
                    continue
                if child.is_dir():
                    count += 1
                    lines.append(f"{prefix}{child.name}/")
                    _walk(child, depth + 1, prefix + "  ")
                else:
                    try:
                        size = child.stat().st_size
                    except OSError:
                        continue
                    if size > MAX_TREE_FILE_BYTES:
                        continue
                    count += 1
                    lines.append(f"{prefix}{child.name}")

        _walk(target, 1, "  ")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Tool 2: grep_search
    # ------------------------------------------------------------------
    def tool_grep_search(self, pattern: str, glob: str = "*.py") -> str:
        if not pattern:
            return "ERROR: pattern cannot be empty."
        try:
            rx = re.compile(pattern)
        except re.error as exc:
            return f"ERROR: Invalid regex pattern: {exc}"

        glob_pat = (glob or "*.py").strip() or "*.py"
        matches: list[str] = []
        max_matches = 80
        for path in sorted(self.repo_dir.rglob("*")):
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            if not path.is_file():
                continue
            rel = path.relative_to(self.repo_dir).as_posix()
            if not (fnmatch.fnmatch(path.name, glob_pat) or fnmatch.fnmatch(rel, glob_pat)):
                continue
            try:
                if path.stat().st_size > MAX_TREE_FILE_BYTES:
                    continue
                text = path.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                continue
            for lineno, line in enumerate(text.splitlines(), start=1):
                if rx.search(line):
                    matches.append(f"{rel}:{lineno}: {line.strip()[:200]}")
                    if len(matches) >= max_matches:
                        matches.append(f"... (truncated at {max_matches} matches)")
                        return "\n".join(matches)
        return "\n".join(matches) if matches else f"No matches for /{pattern}/ in {glob_pat}."

    # ------------------------------------------------------------------
    # Tool 3: read_file
    # ------------------------------------------------------------------
    def tool_read_file(self, path: str, start_line: int = 1, end_line: int = 150) -> str:
        target, rel = self._resolve_safe(path)
        if not target.is_file():
            return f"ERROR: File not found: '{path}'"
        try:
            if target.stat().st_size > MAX_TREE_FILE_BYTES:
                return f"ERROR: File '{rel}' exceeds 5 MB limit."
            lines = target.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        except OSError as exc:
            return f"ERROR: Could not read '{rel}': {exc}"

        self._record_inspected(rel)
        total = len(lines)
        start = max(1, int(start_line or 1))
        end = max(start, int(end_line or (start + 149)))
        if (end - start + 1) > MAX_READ_WINDOW_LINES:
            end = start + MAX_READ_WINDOW_LINES - 1
        end = min(end, total) if total > 0 else 0

        header = f"[{rel}: lines {start}-{end} of {total}]"
        if total == 0:
            return f"{header}\n(empty file)"
        body = [f"{i:4d} | {lines[i - 1]}" for i in range(start, end + 1)]
        return header + "\n" + "\n".join(body)

    # ------------------------------------------------------------------
    # Tool 4: edit_file
    # ------------------------------------------------------------------
    def tool_edit_file(self, path: str, old_str: str, new_str: str) -> str:
        try:
            target, rel = self._resolve_safe(path)
        except ValueError as exc:
            return f"ERROR: {exc}"

        # Strict anti-cheating lock on test files
        is_locked = rel in self.locked_test_hashes or is_test_file(rel)
        allow_repro_create = (
            not self.has_preexisting_tests and Path(rel).name == REPRO_TEST_FILENAME
        )
        if is_locked and not allow_repro_create:
            return (
                f"ERROR: Blocked edit to locked test file '{rel}'. "
                "Existing test files are SHA-256 locked by AegisCI; fix the source code instead."
            )

        if not target.exists():
            if allow_repro_create and old_str == "":
                candidate_text = (new_str or "").rstrip() + "\n"
                if rel.endswith(".py"):
                    try:
                        ast.parse(candidate_text, filename=rel)
                    except SyntaxError as exc:
                        return f"ERROR: SyntaxError in {rel} (line {exc.lineno}): {exc.msg} — file not created."
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(candidate_text, encoding="utf-8")
                if getattr(self, "_modal_session", None) is not None:
                    self._modal_session.sync_file(rel, candidate_text)
                return f"OK: Created synthetic repro test '{rel}' ({len(candidate_text.splitlines())} lines)."
            return f"ERROR: File not found: '{rel}'"

        if not old_str:
            return "ERROR: old_str cannot be empty for an existing file."

        original_bytes = target.read_bytes()
        original_text = original_bytes.decode("utf-8-sig", errors="replace").replace("\r\n", "\n")
        norm_old = old_str.replace("\r\n", "\n")
        norm_new = new_str.replace("\r\n", "\n")
        occurrences = original_text.count(norm_old)
        if occurrences == 0:
            return (
                f"ERROR: old_str not found in '{rel}'. "
                "Read the file again and provide an exact verbatim snippet."
            )
        if occurrences > 1:
            return (
                f"ERROR: old_str matched {occurrences} times in '{rel}'. "
                "Include 2-3 surrounding lines so the match is unique."
            )

        updated_text = original_text.replace(norm_old, norm_new, 1)

        # Single-file AST sandbox guard for custom pasted code
        if self.custom_single_file and rel.endswith(".py") and not allow_repro_create:
            is_safe, reason = validate_custom_code(updated_text)
            if not is_safe:
                return f"ERROR: Sandbox AST guard blocked edit to '{rel}': {reason}"

        # Write and immediately verify AST syntax (auto-revert on SyntaxError)
        target.write_bytes(updated_text.encode("utf-8"))
        if rel.endswith(".py"):
            try:
                ast.parse(updated_text, filename=rel)
            except SyntaxError as exc:
                target.write_bytes(original_bytes)
                return (
                    f"ERROR: Edit to '{rel}' introduced SyntaxError at line {exc.lineno}: "
                    f"{exc.msg}. Change was auto-reverted."
                )

        if getattr(self, "_modal_session", None) is not None:
            self._modal_session.sync_file(rel, updated_text)

        if rel not in self.edited_files and not allow_repro_create:
            self.edited_files.append(rel)
        self._record_inspected(rel)

        mini_diff = "".join(
            list(
                difflib.unified_diff(
                    original_text.splitlines(keepends=True),
                    updated_text.splitlines(keepends=True),
                    fromfile=f"a/{rel}",
                    tofile=f"b/{rel}",
                    n=2,
                )
            )[:40]
        )
        return f"OK: Applied surgical edit to '{rel}' (AST verified).\n{mini_diff}"

    # ------------------------------------------------------------------
    # Tool 5: run_shell
    # ------------------------------------------------------------------
    def tool_run_shell(self, command: str, timeout: int = MAX_SHELL_TIMEOUT_SEC) -> tuple[int, str]:
        ok, argv, reason = validate_and_build_shell_cmd(
            command,
            self.venv_python,
            allow_pip=self.allow_dep_install,
        )
        if not ok:
            msg = f"BLOCKED: {reason}"
            self.last_command_output = msg
            return 126, msg

        clamped_timeout = max(1, min(MAX_SHELL_TIMEOUT_SEC, int(timeout or MAX_SHELL_TIMEOUT_SEC)))
        
        try:
            from agent.sandbox_runner import ModalSandboxSession, get_sandbox_runner, sandbox_runner_mode
            if sandbox_runner_mode() == "modal":
                is_pip = ("pip" in argv and "install" in argv)
                modal_argv = list(argv)
                if modal_argv and modal_argv[0].lower().endswith(("python", "python3", "python.exe")):
                    modal_argv[0] = "python"
                import shlex
                modal_cmd = " ".join(shlex.quote(a) for a in modal_argv)
                if is_pip:
                    sres = get_sandbox_runner().run_command(
                        self.repo_dir,
                        modal_cmd,
                        timeout=clamped_timeout,
                        allow_network=True,
                    )
                else:
                    if self._modal_session is None:                        
                        sess = ModalSandboxSession(
                            self.repo_dir,
                            timeout=max(180, int(MAX_WALL_TIME_SEC)),
                        )
                        sess.start(allow_dep_install=self.allow_dep_install)
                        self._modal_session = sess
                    sres = self._modal_session.run_command(modal_cmd, timeout=clamped_timeout)
                combined = ((sres.stdout or "") + "\n" + (sres.stderr or "")).strip()
                if len(combined) > MAX_SHELL_OUTPUT_CHARS:
                    combined = "... [truncated] ...\n" + combined[-MAX_SHELL_OUTPUT_CHARS:]
                self.last_command_output = combined
                return int(sres.exit_code), combined or "(no output)"
        except Exception:
            self.close()

        try:
            proc = subprocess.run(
                argv,
                cwd=str(self.repo_dir),
                capture_output=True,
                text=True,
                timeout=clamped_timeout,
                env=self.sanitized_env(),
            )
            combined = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
            if len(combined) > MAX_SHELL_OUTPUT_CHARS:
                combined = "... [truncated] ...\n" + combined[-MAX_SHELL_OUTPUT_CHARS:]
            self.last_command_output = combined
            return int(proc.returncode), combined or "(no output)"
        except subprocess.TimeoutExpired as exc:
            out = ((exc.stdout or "") if isinstance(exc.stdout, str) else "") + "\n" + (
                (exc.stderr or "") if isinstance(exc.stderr, str) else ""
            )
            msg = f"TIMEOUT after {clamped_timeout}s.\n{out[-2000:]}".strip()
            self.last_command_output = msg
            return 124, msg
        except Exception as exc:
            msg = f"EXECUTION ERROR: {exc}"
            self.last_command_output = msg
            return 1, msg

    # ------------------------------------------------------------------
    # Outer-Shell Anti-Hallucination Gate
    # ------------------------------------------------------------------
    def verify_submission_gate(
        self,
        *,
        verification_command: str,
        files_changed: list[str],
    ) -> tuple[bool, dict[str, Any]]:
        """Independently verify SHA-256 test hashes, real diff, and re-run verification command."""
        # (a) Independent SHA-256 test integrity check
        current_hashes = hash_test_files(self.repo_dir)
        comparable_hashes = {
            k: v
            for k, v in current_hashes.items()
            if not (not self.has_preexisting_tests and Path(k).name == REPRO_TEST_FILENAME)
        }
        if comparable_hashes != self.locked_test_hashes:
            tampered: list[str] = []
            for rel, expected in self.locked_test_hashes.items():
                if comparable_hashes.get(rel) != expected:
                    tampered.append(rel)
                    # Restore tampered locked test file from immutable Turn-0 snapshot
                    if rel in self.snapshot_files:
                        dest = self.repo_dir / rel
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(self.snapshot_files[rel])
            for rel in comparable_hashes:
                if rel not in self.locked_test_hashes:
                    tampered.append(rel)
            return False, {
                "gate_error": (
                    "ANTI-CHEATING GATE FAILED: Locked test file SHA-256 hash mismatch detected "
                    f"for {', '.join(sorted(set(tampered)))}. Tampered test files were restored "
                    "from immutable snapshot. Fix the source code without modifying tests."
                ),
                "test_integrity": "TAMPERED",
                "tampered_files": sorted(set(tampered)),
            }

        # (b) Compute real diff against immutable Turn-0 snapshot
        staged_patches: dict[str, str] = {}
        for path in sorted(self.repo_dir.rglob("*.py")):
            if any(part in SKIP_DIRS for part in path.parts):
                continue
            rel = path.relative_to(self.repo_dir).as_posix()
            if not self.has_preexisting_tests and Path(rel).name == REPRO_TEST_FILENAME:
                continue
            current_bytes = path.read_bytes()
            orig_bytes = self.snapshot_files.get(rel)
            if orig_bytes != current_bytes:
                text = current_bytes.decode("utf-8-sig", errors="replace")
                try:
                    ast.parse(text, filename=rel)
                except SyntaxError as exc:
                    return False, {
                        "gate_error": f"AST GATE FAILED: SyntaxError in '{rel}' line {exc.lineno}: {exc.msg}",
                        "test_integrity": "VERIFIED",
                    }
                staged_patches[rel] = text

        diff_text = _build_unified_diff(self.snapshot_files, staged_patches)

        # (c) Independently re-run the verification command in the isolated venv
        cmd = (verification_command or "").strip() or "pytest -q"
        # Ensure verification command is actually a test runner (not pip install / compileall)
        ok_cmd, argv, reason = validate_and_build_shell_cmd(cmd, self.venv_python, allow_pip=False)
        if not ok_cmd or "-m" not in argv or "pytest" not in argv:
            cmd = "pytest -q"
        rc, output = self.tool_run_shell(cmd, timeout=MAX_SHELL_TIMEOUT_SEC)
        if rc != 0:
            return False, {
                "gate_error": (
                    f"VERIFICATION GATE FAILED: `{cmd}` exited with code {rc}.\n{output}"
                ),
                "test_integrity": "VERIFIED",
                "verification_output": output,
                "exit_code": rc,
            }

        return True, {
            "test_integrity": "VERIFIED",
            "staged_patches": staged_patches,
            "diff_text": diff_text,
            "verification_command": cmd,
            "verification_output": output,
            "test_hashes": current_hashes,
        }


def _summarize_tool_call(name: str, args: dict[str, Any], outcome: str = "") -> str:
    if name == "list_tree":
        p = args.get("path", ".")
        return f"List tree {p} (depth={args.get('max_depth', 3)})"
    if name == "grep_search":
        return f"Grep /{args.get('pattern', '')}/ in {args.get('glob', '*.py')}"
    if name == "read_file":
        return f"Read {args.get('path', '')}:{args.get('start_line', 1)}-{args.get('end_line', 150)}"
    if name == "edit_file":
        return f"Edit {args.get('path', '')}" + (f" -> {outcome}" if outcome else "")
    if name == "run_shell":
        cmd = str(args.get("command", ""))[:90]
        return f"Run `{cmd}`" + (f" -> {outcome}" if outcome else "")
    if name == "submit_fix":
        files = args.get("files_changed") or []
        return f"Submit fix ({', '.join(files[:3]) or 'no-diff'})" + (f" -> {outcome}" if outcome else "")
    return f"{name}({json.dumps(args)[:80]})"


def _stepper_node_for_tool(tool_name: str) -> str:
    if tool_name in ("list_tree", "grep_search", "read_file"):
        return "researcher"
    if tool_name == "edit_file":
        return "patcher"
    if tool_name in ("run_shell", "submit_fix"):
        return "verifier"
    return "researcher"


@dataclass
class AutonomousRunResult:
    status: str  # "VERIFIED" | "ALREADY_PASSED" | "ESCALATED_MAX_TURNS" | "ESCALATED_TIME_BUDGET"
    root_cause: str = ""
    staged_patches: dict[str, str] = field(default_factory=dict)
    diff_text: str = ""
    verification_command: str = "pytest -q"
    verification_output: str = ""
    test_hashes: dict[str, str] = field(default_factory=dict)
    inspected_files: list[str] = field(default_factory=list)
    python_executable: str = ""
    venv_dir: str = ""
    llm_usage: dict[str, Any] = field(default_factory=dict)
    trajectory: list[dict[str, Any]] = field(default_factory=list)
    trace_events: list[dict[str, Any]] = field(default_factory=list)
    escalation_reason: str = ""
    escalation_tail: str = ""
    auto_hunt: bool = False


class AutonomousSWEEngine:
    """Bounded ReAct 6-tool coding agent with immutable outer-shell SHA-256 verification."""

    def __init__(
        self,
        *,
        router: LLMRouter | None = None,
        max_turns: int = MAX_TURNS,
        max_wall_time_sec: float = MAX_WALL_TIME_SEC,
    ) -> None:
        self.router = router or LLMRouter()
        self.max_turns = max(1, int(max_turns))
        self.max_wall_time_sec = float(max_wall_time_sec)

    def run(
        self,
        repo_dir: str | Path,
        *,
        custom_single_file: bool = False,
        allow_dep_install: bool | None = None,
        existing_venv_python: str | None = None,
        on_trace: Callable[[dict[str, Any]], None] | None = None,
        initial_hint: str = "",
    ) -> AutonomousRunResult:
        wall_start = time.perf_counter()
        sandbox = IsolatedWorkspaceSandbox(
            repo_dir,
            custom_single_file=custom_single_file,
            allow_dep_install=allow_dep_install,
            existing_venv_python=existing_venv_python,
        )
        trace_events: list[dict[str, Any]] = []
        trajectory: list[dict[str, Any]] = []

        def emit_trace(
            node: str,
            status: str,
            started_at: float,
            summary: str,
            extra: dict[str, Any] | None = None,
        ) -> None:
            evt: dict[str, Any] = {
                "node": node,
                "status": status,
                "latency_ms": round((time.perf_counter() - started_at) * 1000, 1),
                "summary": summary,
            }
            if extra:
                evt.update(extra)
            trace_events.append(evt)
            if on_trace:
                try:
                    on_trace(evt)
                except Exception:
                    pass

        # Outer-shell Turn 0 telemetry
        init_t0 = time.perf_counter()
        locked_count = len(sandbox.locked_test_hashes)
        emit_trace(
            "triage",
            "OK",
            init_t0,
            f"Outer shell initialized: {len(sandbox.snapshot_files)} files snapshotted, "
            f"{locked_count} test file(s) SHA-256 locked, isolated venv ready "
            f"({self.router.provider}/{self.router.model_id})",
            {"provider": self.router.provider, "model_id": self.router.model_id},
        )

        user_prompt = (
            "Diagnose and fix all failing tests in this Python workspace.\n"
            f"- Locked pre-existing test files ({locked_count}): "
            f"{', '.join(sorted(sandbox.locked_test_hashes)[:12]) or 'NONE (zero-test repo: you may create test_aegis_repro.py)'}\n"
            f"- Max turns: {self.max_turns}, wall budget: {int(self.max_wall_time_sec)}s.\n"
        )
        if initial_hint:
            user_prompt += f"\nContext hint:\n{initial_hint}\n"
        try:
            from agent.fast_ingest import build_ast_repomap
            repomap_block = build_ast_repomap(sandbox.repo_dir).to_prompt_block()
            if repomap_block:
                user_prompt += (
                    "\n" + repomap_block
                    + "\n- Tip: For large suites, start with `python -m pytest -x --tb=short -q` for 1-second fail-fast signal.\n"
                )
        except Exception:
            pass

        messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]

        for turn in range(1, self.max_turns + 1):
            elapsed = time.perf_counter() - wall_start
            if elapsed >= self.max_wall_time_sec:
                reason = (
                    f"Escalated: wall-time budget ({int(self.max_wall_time_sec)}s) exhausted "
                    f"after {turn - 1} turns."
                )
                return self._build_escalation(
                    "ESCALATED_TIME_BUDGET",
                    reason,
                    sandbox,
                    trace_events,
                    trajectory,
                )

            turn_t0 = time.perf_counter()
            try:
                resp = self.router.chat_with_tools(
                    system_prompt=SWE_SYSTEM_PROMPT,
                    messages=messages,
                    tools=SWE_TOOL_DEFS,
                    temperature=0.0,
                )
            except Exception as exc:
                emit_trace(
                    "verifier",
                    "FAILED",
                    turn_t0,
                    f"Turn {turn}: LLM router error ({type(exc).__name__}: {str(exc)[:180]})",
                    {"turn": turn, "llm_usage": self.router.usage.to_dict()},
                )
                return self._build_escalation(
                    "ESCALATED_MAX_TURNS",
                    f"LLM router error on turn {turn}: {exc}",
                    sandbox,
                    trace_events,
                    trajectory,
                )

            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": resp.text,
                "tool_calls": [
                    {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                    for tc in resp.tool_calls
                ],
            }
            messages.append(assistant_msg)

            if not resp.tool_calls:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "You did not invoke a tool. Use one of the 6 tools "
                            "(list_tree, grep_search, read_file, edit_file, run_shell, submit_fix)."
                        ),
                    }
                )
                emit_trace(
                    "researcher",
                    "OK",
                    turn_t0,
                    f"Turn {turn}: Agent responded without tool call; nudged to use tools",
                    {"turn": turn, "llm_usage": self.router.usage.to_dict()},
                )
                continue

            for tc in resp.tool_calls:
                tool_t0 = time.perf_counter()
                tname = tc.name
                targs = tc.arguments or {}
                step_node = _stepper_node_for_tool(tname)

                if tname == "list_tree":
                    tool_out = sandbox.tool_list_tree(
                        path=str(targs.get("path", ".")),
                        max_depth=int(targs.get("max_depth", 3) or 3),
                    )
                    t_status = "FAILED" if tool_out.startswith("ERROR:") else "OK"
                    summary = f"Turn {turn} · {_summarize_tool_call(tname, targs)}"

                elif tname == "grep_search":
                    tool_out = sandbox.tool_grep_search(
                        pattern=str(targs.get("pattern", "")),
                        glob=str(targs.get("glob", "*.py")),
                    )
                    t_status = "FAILED" if tool_out.startswith("ERROR:") else "OK"
                    summary = f"Turn {turn} · {_summarize_tool_call(tname, targs)}"

                elif tname == "read_file":
                    tool_out = sandbox.tool_read_file(
                        path=str(targs.get("path", "")),
                        start_line=int(targs.get("start_line", 1) or 1),
                        end_line=int(targs.get("end_line", 150) or 150),
                    )
                    t_status = "FAILED" if tool_out.startswith("ERROR:") else "OK"
                    summary = f"Turn {turn} · {_summarize_tool_call(tname, targs)}"

                elif tname == "edit_file":
                    tool_out = sandbox.tool_edit_file(
                        path=str(targs.get("path", "")),
                        old_str=str(targs.get("old_str", "")),
                        new_str=str(targs.get("new_str", "")),
                    )
                    t_status = "OK" if tool_out.startswith("OK:") else "FAILED"
                    outcome = "OK" if t_status == "OK" else "BLOCKED/ERROR"
                    summary = f"Turn {turn} · {_summarize_tool_call(tname, targs, outcome)}"

                elif tname == "run_shell":
                    rc, tool_out = sandbox.tool_run_shell(
                        command=str(targs.get("command", "")),
                        timeout=int(targs.get("timeout", MAX_SHELL_TIMEOUT_SEC) or MAX_SHELL_TIMEOUT_SEC),
                    )
                    t_status = "PASSED" if rc == 0 else "FAILED"
                    outcome = "PASSED" if rc == 0 else f"EXIT {rc}"
                    summary = f"Turn {turn} · {_summarize_tool_call(tname, targs, outcome)}"

                elif tname == "submit_fix":
                    root_cause = str(targs.get("root_cause", "")).strip()
                    files_changed = list(targs.get("files_changed") or [])
                    ver_cmd = str(targs.get("verification_command", "pytest -q")).strip()
                    gate_ok, gate_info = sandbox.verify_submission_gate(
                        verification_command=ver_cmd,
                        files_changed=files_changed,
                    )
                    if gate_ok:
                        staged = gate_info["staged_patches"]
                        status_label = "ALREADY_PASSED" if not staged else "VERIFIED"
                        summary = (
                            f"Turn {turn} · Outer Gate PASSED: SHA-256 verified, "
                            f"`{gate_info['verification_command']}` exit 0 "
                            f"({len(staged)} file(s) changed | "
                            f"{self.router.usage.input_tokens + self.router.usage.output_tokens} tokens, "
                            f"${self.router.usage.estimated_cost_usd:.4f})"
                        )
                        emit_trace(
                            "verifier",
                            "PASSED",
                            tool_t0,
                            summary,
                            {
                                "turn": turn,
                                "tool": tname,
                                "llm_usage": self.router.usage.to_dict(),
                            },
                        )
                        trajectory.append(
                            {
                                "turn": turn,
                                "tool": tname,
                                "args": targs,
                                "status": "PASSED",
                                "output_tail": gate_info["verification_output"][-800:],
                            }
                        )

                        sandbox.close()                        
                        return AutonomousRunResult(
                            status=status_label,
                            root_cause=root_cause,
                            staged_patches=staged,
                            diff_text=gate_info["diff_text"],
                            verification_command=gate_info["verification_command"],
                            verification_output=gate_info["verification_output"],
                            test_hashes=gate_info["test_hashes"],
                            inspected_files=list(sandbox.inspected_files),
                            python_executable=sandbox.venv_python,
                            venv_dir=str(sandbox.venv_dir) if sandbox.venv_dir else "",
                            llm_usage=self.router.usage.to_dict(),
                            trajectory=trajectory,
                            trace_events=trace_events,
                            auto_hunt=not sandbox.has_preexisting_tests,
                        )
                    else:
                        tool_out = str(gate_info.get("gate_error", "Verification gate failed."))
                        t_status = "FAILED"
                        summary = f"Turn {turn} · Outer Gate FAILED (feeding error back for self-correction)"

                else:
                    tool_out = f"ERROR: Unknown tool '{tname}'."
                    t_status = "FAILED"
                    summary = f"Turn {turn} · Unknown tool '{tname}'"

                trajectory.append(
                    {
                        "turn": turn,
                        "tool": tname,
                        "args": targs,
                        "status": t_status,
                        "output_tail": tool_out[-600:],
                    }
                )
                emit_trace(
                    step_node,
                    t_status,
                    tool_t0,
                    summary,
                    {
                        "turn": turn,
                        "tool": tname,
                        "llm_usage": self.router.usage.to_dict(),
                    },
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tname,
                        "content": tool_out,
                    }
                )

        reason = (
            f"Escalated: reached MAX_TURNS ({self.max_turns}) without passing "
            "independent outer-shell SHA-256 + pytest verification."
        )
        return self._build_escalation(
            "ESCALATED_MAX_TURNS",
            reason,
            sandbox,
            trace_events,
            trajectory,
        )

    def _build_escalation(
        self,
        status: str,
        reason: str,
        sandbox: IsolatedWorkspaceSandbox,
        trace_events: list[dict[str, Any]],
        trajectory: list[dict[str, Any]],
    ) -> AutonomousRunResult:
        traj_lines = [
            f"Turn {item['turn']}: {item['tool']} [{item['status']}]"
            for item in trajectory[-18:]
        ]

        sandbox.close()        
        tail_blob = "\n".join(traj_lines)
        if sandbox.last_command_output:
            tail_blob += "\n\n--- Last Command Output ---\n" + sandbox.last_command_output[-2500:]
        return AutonomousRunResult(
            status=status,
            verification_output=sandbox.last_command_output,
            test_hashes=sandbox.locked_test_hashes,
            inspected_files=list(sandbox.inspected_files),
            python_executable=sandbox.venv_python,
            venv_dir=str(sandbox.venv_dir) if sandbox.venv_dir else "",
            llm_usage=self.router.usage.to_dict(),
            trajectory=trajectory,
            trace_events=trace_events,
            escalation_reason=reason,
            escalation_tail=tail_blob.strip(),
            auto_hunt=not sandbox.has_preexisting_tests,
        )


def autonomous_swe_node(state: AgentState) -> dict[str, Any]:
    """Graph node wrapping AutonomousSWEEngine for full compatibility with Critic & HITL Approval."""
    repo_dir = Path(state["repo_dir"]).resolve()
    on_trace = state.get("_on_trace")
    is_custom_single = (
        state.get("target_file") == "solution.py"
        and len(list(repo_dir.glob("*.py"))) <= 3
    )

    hint_parts: list[str] = []
    if state.get("critic_report"):
        critic_err = state.get("ci_logs", "")
        hint_parts.append(
            f"Previous patch passed repo tests but Adversarial Critic flagged an issue:\n{critic_err[:1500]}"
        )
    elif state.get("target_file"):
        hint_parts.append(f"Suggested starting target file: {state['target_file']}")

    engine = AutonomousSWEEngine()
    result = engine.run(
        repo_dir,
        custom_single_file=is_custom_single,
        allow_dep_install=bool(state.get("install_deps", True)),
        existing_venv_python=state.get("python_executable") or None,
        on_trace=on_trace if callable(on_trace) else None,
        initial_hint="\n".join(hint_parts),
    )

    primary_target = (
        sorted(result.staged_patches)[0]
        if result.staged_patches
        else (state.get("target_file") or "")
    )
    primary_code = result.staged_patches.get(primary_target, "")
    first_test = next(iter(result.test_hashes), state.get("test_file") or "")
    test_contents = ""
    if first_test and (repo_dir / first_test).is_file():
        test_contents = (repo_dir / first_test).read_text(encoding="utf-8-sig", errors="replace")
    file_contents = ""
    if primary_target and (repo_dir / primary_target).is_file():
        file_contents = (repo_dir / primary_target).read_text(encoding="utf-8-sig", errors="replace")

    common_updates: dict[str, Any] = {
        "target_file": primary_target,
        "test_file": first_test,
        "file_contents": file_contents,
        "test_contents": test_contents,
        "test_hashes": result.test_hashes,
        "inspected_files": result.inspected_files,
        "python_executable": result.python_executable,
        "env_cache_key": result.venv_dir,
        "ci_logs": result.verification_output,
        "llm_usage": result.llm_usage,
        "swe_trajectory": result.trajectory,
        "verification_command": result.verification_command,
        "auto_hunt": result.auto_hunt,
        "trace_events": result.trace_events,
    }

    if result.status == "ALREADY_PASSED":
        return {
            **common_updates,
            "test_status": "PASSED",
            "staged_patches": {},
            "current_patch": None,
            "diff_text": "",
        }

    if result.status == "VERIFIED":
        return {
            **common_updates,
            "test_status": "VERIFIED",
            "staged_patches": result.staged_patches,
            "diff_text": result.diff_text,
            "current_patch": {
                "explanation": result.root_cause or "Autonomous SWE verified fix",
                "fixed_code": primary_code,
            },
            "triage_report": {
                "error_type": "AutonomousSWEFix",
                "error_summary": result.root_cause or "Autonomous SWE verified fix",
            },
        }

    return {
        **common_updates,
        "test_status": "FAILED",
        "escalation_reason": result.escalation_reason,
        "escalation_tail": result.escalation_tail,
        "final_status": result.status,
    }
