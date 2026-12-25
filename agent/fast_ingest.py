"""Fast Repository Ingestion, AST Symbol RepoMap & Monorepo Sub-Package Discovery.

Designed to make large repo analysis & triage start in 1-3 seconds:
1. `fetch_github_sparse_tree`: uses GitHub's Git Trees API (`recursive=1`) + parallel
   raw file fetches to grab ONLY Python sources, tests, and dependency manifests
   (skipping docs, images, binaries, C/Rust/JS assets, and huge fixtures).
   Gracefully signals fallback if GitHub API rate-limits.
2. `build_ast_repomap`: parses `.py` files with stdlib `ast` in milliseconds,
   extracting compact symbol signatures + an import reverse-dependency map
   linking tests -> source modules to eliminate blind Turn 1-5 exploration.
3. `detect_monorepo_packages`: finds sub-packages (`libs/*/pyproject.toml`,
   `packages/*/pyproject.toml`) for targeted fail-fast `pytest -x` scoping.
"""
from __future__ import annotations

import ast
import concurrent.futures
import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

GITHUB_REPO_RE = re.compile(r"^https://github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?/?$")

ALLOWED_EXTENSIONS = {".py", ".pyi"}
ALLOWED_FILENAMES = {
    "pyproject.toml",
    "requirements.txt",
    "requirements-dev.txt",
    "requirements-test.txt",
    "setup.py",
    "setup.cfg",
    "pytest.ini",
    "tox.ini",
    "conftest.py",
}
SKIP_DIR_PARTS = {
    ".git",
    ".github",
    ".venv",
    "venv",
    "node_modules",
    "docs",
    "doc",
    "examples",
    "benchmarks",
    "assets",
    "images",
    "img",
    "media",
    "site",
    "dist",
    "build",
    "__pycache__",
    "data",
    "site-packages",
    ".tox",
    ".mypy_cache",
    ".ruff_cache",
    "aegis_ci_stress_test",
}


def parse_github_owner_repo(repo_url: str) -> Optional[Tuple[str, str]]:
    m = GITHUB_REPO_RE.match((repo_url or "").strip())
    if not m:
        return None
    owner, repo = m.group(1), m.group(2)
    if repo.endswith(".git"):
        repo = repo[:-4]
    return owner, repo


def _is_relevant_repo_path(rel_path: str, size: int = 0, max_file_bytes: int = 512_000) -> bool:
    if size and size > max_file_bytes:
        return False
    norm = rel_path.replace("\\", "/").lstrip("/")
    if not norm or ".." in norm.split("/"):
        return False
    parts = norm.split("/")
    if any(p.lower() in SKIP_DIR_PARTS for p in parts[:-1]):
        return False
    name = parts[-1]
    if name.lower() in ALLOWED_FILENAMES:
        return True
    _, ext = os.path.splitext(name.lower())
    return ext in ALLOWED_EXTENSIONS


def fetch_github_sparse_tree(
    repo_url: str,
    dest_dir: Path,
    *,
    max_files: int = 180,
    max_workers: int = 32,
    timeout_sec: int = 15,
) -> Dict[str, object]:
    """Download only Python code + manifests via GitHub Trees API in parallel.

    Returns metadata dict `{ok, method, owner, repo, branch, downloaded_files,
    skipped_files, elapsed_ms, error}`. Caller falls back to zipball on `ok=False`.
    """
    t0 = time.perf_counter()
    parsed = parse_github_owner_repo(repo_url)
    if not parsed:
        return {"ok": False, "error": "Invalid GitHub URL"}
    owner, repo = parsed

    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "AegisCI-FastIngest/1.0",
    }
    gh_token = os.getenv("GITHUB_TOKEN", "").strip()
    if gh_token:
        headers["Authorization"] = f"Bearer {gh_token}"

    branch = "HEAD"
    tree_data = None
    for ref in ("HEAD", "main", "master"):
        tree_url = f"https://api.github.com/repos/{owner}/{repo}/git/trees/{ref}?recursive=1"
        req = urllib.request.Request(tree_url, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                tree_data = json.loads(resp.read().decode("utf-8", errors="replace"))
                branch = ref
                break
        except urllib.error.HTTPError as e:
            if e.code in (403, 429):
                return {
                    "ok": False,
                    "error": f"GitHub API rate limit ({e.code})",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
                }
            continue
        except Exception as e:
            return {
                "ok": False,
                "error": f"{type(e).__name__}: {e}",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
            }

    if not tree_data or "tree" not in tree_data:
        return {
            "ok": False,
            "error": "Could not load GitHub tree",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    candidates: List[str] = []
    total_blobs = 0
    for node in tree_data.get("tree", []):
        if node.get("type") != "blob":
            continue
        total_blobs += 1
        p = str(node.get("path") or "")
        sz = int(node.get("size") or 0)
        if _is_relevant_repo_path(p, size=sz):
            candidates.append(p)

    if not candidates:
        return {
            "ok": False,
            "error": "No Python files found in sparse tree",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
        }

    # Prioritize manifests and test files + shallow Python source modules when huge
    def _rank(path: str) -> Tuple[int, int, str]:
        low = path.lower()
        name = low.rsplit("/", 1)[-1]
        is_manifest = 0 if name in ALLOWED_FILENAMES else 1
        is_test = 1 if ("test" in name) else 0
        depth = low.count("/")
        return (is_manifest, depth, f"{is_test}:{low}")

    candidates.sort(key=_rank)
    selected = candidates[:max_files]
    dest = Path(dest_dir).resolve()
    dest.mkdir(parents=True, exist_ok=True)

    downloaded = 0

    def _download_one(rel: str) -> bool:
        raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{rel}"
        r = urllib.request.Request(raw_url, headers={"User-Agent": "AegisCI-FastIngest/1.0"})
        try:
            with urllib.request.urlopen(r, timeout=timeout_sec) as resp:
                data = resp.read()
            out = (dest / rel).resolve()
            if dest not in out.parents and out != dest:
                return False
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)
            return True
        except Exception:
            return False

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        for ok in pool.map(_download_one, selected):
            if ok:
                downloaded += 1

    return {
        "ok": downloaded > 0,
        "method": "github_trees_sparse",
        "owner": owner,
        "repo": repo,
        "branch": branch,
        "total_repo_blobs": total_blobs,
        "python_candidates": len(candidates),
        "downloaded_files": downloaded,
        "truncated": bool(tree_data.get("truncated")) or len(candidates) > max_files,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


@dataclass
class RepoMapSummary:
    total_py_files: int = 0
    test_files: List[str] = field(default_factory=list)
    monorepo_packages: List[str] = field(default_factory=list)
    symbol_index: Dict[str, List[str]] = field(default_factory=dict)
    test_to_sources: Dict[str, List[str]] = field(default_factory=dict)
    elapsed_ms: float = 0.0

    def to_prompt_block(self, max_files: int = 25) -> str:
        lines: List[str] = [
            f"FAST AST REPOMAP ({self.total_py_files} Python files indexed in {self.elapsed_ms:.0f}ms):"
        ]
        if self.monorepo_packages:
            lines.append(f"- Monorepo packages detected: {', '.join(self.monorepo_packages[:8])}")
        if self.test_to_sources:
            lines.append("- Test -> Source import links:")
            for tfile, srcs in list(self.test_to_sources.items())[:10]:
                lines.append(f"  * {tfile} -> {', '.join(srcs[:5])}")
        elif self.test_files:
            lines.append(f"- Test files: {', '.join(self.test_files[:12])}")

        lines.append("- Key modules & top symbols:")
        # Show source files with most symbols first (skip tests so source stays concise)
        src_items = [
            (f, syms)
            for f, syms in self.symbol_index.items()
            if syms and not Path(f).name.startswith("test_")
        ]
        src_items.sort(key=lambda kv: (-len(kv[1]), kv[0]))
        for f, syms in src_items[:max_files]:
            lines.append(f"  * {f}: {', '.join(syms[:8])}")
        return "\n".join(lines)


def detect_monorepo_packages(repo_dir: Path) -> List[str]:
    root = Path(repo_dir).resolve()
    packages: List[str] = []
    for base_name in ("libs", "packages", "src"):
        sub = root / base_name
        if not sub.is_dir():
            continue
        for child in sorted(sub.iterdir()):
            if child.is_dir() and (
                (child / "pyproject.toml").is_file() or (child / "setup.py").is_file()
            ):
                packages.append(child.relative_to(root).as_posix())
    return packages[:12]


def build_ast_repomap(repo_dir: Path, *, max_files: int = 350) -> RepoMapSummary:
    """Parse Python files using stdlib `ast` to build a Turn-0 symbol map and import links."""
    t0 = time.perf_counter()
    root = Path(repo_dir).resolve()
    summary = RepoMapSummary(monorepo_packages=detect_monorepo_packages(root))

    py_files: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIR_PARTS and not d.startswith(".")]
        for fname in filenames:
            if fname.endswith(".py"):
                py_files.append(Path(dirpath) / fname)
                if len(py_files) >= max_files:
                    break
        if len(py_files) >= max_files:
            break

    summary.total_py_files = len(py_files)
    module_to_rel: Dict[str, str] = {}
    parsed_imports: Dict[str, Set[str]] = {}

    for fpath in py_files:
        rel = fpath.relative_to(root).as_posix()
        mod = rel[:-3].replace("/", ".")
        if mod.endswith(".__init__"):
            mod = mod[:-9]
        module_to_rel[mod] = rel
        if Path(rel).name.startswith("test_") or rel.endswith("_test.py"):
            summary.test_files.append(rel)

        try:
            src = fpath.read_text(encoding="utf-8-sig", errors="replace")
            tree = ast.parse(src, filename=rel)
        except Exception:
            continue

        syms: List[str] = []
        imps: Set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                methods = [
                    n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                if methods:
                    syms.append(f"class {node.name}({', '.join(methods[:4])})")
                else:
                    syms.append(f"class {node.name}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                syms.append(f"{node.name}()")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    imps.add(alias.name)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imps.add(node.module)

        summary.symbol_index[rel] = syms
        parsed_imports[rel] = imps

    # Resolve test -> local source edges
    for tfile in sorted(summary.test_files):
        linked: List[str] = []
        for imp in sorted(parsed_imports.get(tfile, set())):
            if imp in module_to_rel and module_to_rel[imp] != tfile:
                linked.append(module_to_rel[imp])
            else:
                # Try parent module match (e.g. from pkg.sub import fn)
                parts = imp.split(".")
                for cut in range(len(parts) - 1, 0, -1):
                    prefix = ".".join(parts[:cut])
                    if prefix in module_to_rel and module_to_rel[prefix] != tfile:
                        linked.append(module_to_rel[prefix])
                        break
        if linked:
            # Deduplicate preserving order
            summary.test_to_sources[tfile] = list(dict.fromkeys(linked))

    summary.elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    return summary
