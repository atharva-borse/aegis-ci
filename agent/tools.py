import hashlib
from pathlib import Path
from typing import Any

SKIP_DIRS = {
    "__pycache__", ".venv", "venv", ".git", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", ".tox", "node_modules", "__MACOSX", "env_cache",
}


def _resolve_safe(repo_dir: str | Path, rel_path: str) -> Path:
    """Resolve rel_path strictly inside repo_dir, blocking path traversal."""
    root = Path(repo_dir).resolve()
    candidate = (root / rel_path).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"Path traversal blocked: '{rel_path}' escapes repo_dir.")
    return candidate


def list_repo_files(repo_dir: str | Path) -> list[str]:
    """List all relative .py file paths inside repo_dir."""
    root = Path(repo_dir).resolve()
    files: list[str] = []
    for path in root.rglob("*.py"):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        files.append(path.relative_to(root).as_posix())
    return sorted(files)


def read_repo_file(repo_dir: str | Path, rel_path: str) -> str:
    """Safely read a UTF-8 file inside repo_dir."""
    target = _resolve_safe(repo_dir, rel_path)
    if not target.is_file():
        raise FileNotFoundError(f"File not found in repo: '{rel_path}'")
    return target.read_text(encoding="utf-8-sig")


def search_in_repo(repo_dir: str | Path, query: str) -> list[dict[str, Any]]:
    """Search .py files inside repo_dir for query and return matching paths and lines."""
    if not query:
        return []

    matches: list[dict[str, Any]] = []
    for rel_path in list_repo_files(repo_dir):
        content = read_repo_file(repo_dir, rel_path)
        for line_no, line in enumerate(content.splitlines(), start=1):
            if query in line:
                matches.append(
                    {
                        "path": rel_path,
                        "line": line_no,
                        "text": line.strip(),
                    }
                )
    return matches


def is_test_file(rel_path: str) -> bool:
    """Return True if a relative path is a pytest test file."""
    name = Path(rel_path).name
    return name.startswith(("test_", "tests_")) or name.endswith("_test.py")


def hash_test_files(repo_dir: str | Path) -> dict[str, str]:
    """Return {rel_path: sha256_hex} for all test_*.py / *_test.py files in repo_dir."""
    hashes: dict[str, str] = {}
    root = Path(repo_dir).resolve()
    for rel_path in list_repo_files(root):
        if is_test_file(rel_path):
            raw = (root / rel_path).read_bytes()
            hashes[rel_path] = hashlib.sha256(raw).hexdigest()
    return hashes
