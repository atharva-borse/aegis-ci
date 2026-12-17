from __future__ import annotations

import ast
import configparser
import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import tomllib
from pathlib import Path

from agent.storage import get_data_dir

MAX_CACHED_ENVS = 8
PIP_INSTALL_TIMEOUT_S = 300

_ENV_CREATE_LOCKS: dict[str, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()
_PKG_NAME_RE = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")

# Map common Python import names / pytest markers to PyPI distribution names.
_MODULE_TO_PACKAGE: dict[str, str] = {
    "anyio": "anyio[trio]",
    "bs4": "beautifulsoup4",
    "cv2": "opencv-python-headless",
    "dirty_equals": "dirty-equals",
    "dotenv": "python-dotenv",
    "email_validator": "email-validator",
    "fastapi_cli": "fastapi-cli",
    "git": "gitpython",
    "github": "pygithub",
    "googleapiclient": "google-api-python-client",
    "httpx": "httpx",
    "imblearn": "imbalanced-learn",
    "inline_snapshot": "inline-snapshot",
    "jose": "python-jose",
    "jwt": "pyjwt",
    "multipart": "python-multipart",
    "PIL": "pillow",
    "pkg_resources": "setuptools",
    "pydantic_ai": "pydantic-ai-slim",
    "pydantic_extra_types": "pydantic-extra-types",
    "pydantic_settings": "pydantic-settings",
    "pytest_asyncio": "pytest-asyncio",
    "pytest_cov": "pytest-cov",
    "pytest_httpbin": "pytest-httpbin",
    "pytest_mock": "pytest-mock",
    "pytest_timeout": "pytest-timeout",
    "pytest_xdist": "pytest-xdist",
    "python_multipart": "python-multipart",
    "sklearn": "scikit-learn",
    "slugify": "python-slugify",
    "trio": "trio",
    "typing_inspection": "typing-inspection",
    "yaml": "pyyaml",
}

_STRIPPED_SECRET_ENV_KEYS = {
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "GITHUB_CLIENT_SECRET",
    "GITHUB_WEBHOOK_SECRET",
    "SESSION_SECRET",
}


def is_dep_install_allowed() -> bool:
    """Return True when isolated per-repo dependency installation is enabled."""
    return os.getenv("ALLOW_DEP_INSTALL", "true").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _sanitized_env() -> dict[str, str]:
    return {
        k: v
        for k, v in os.environ.items()
        if k not in _STRIPPED_SECRET_ENV_KEYS
    }


def _env_cache_root() -> Path:
    base = get_data_dir()
    root = (base / "env_cache").resolve()
    if not root.is_relative_to(base):
        raise ValueError("Invalid AEGIS_DATA_DIR configuration.")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _venv_python_path(venv_dir: Path) -> Path:
    if os.name == "nt":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def _norm_pkg_name(spec: str) -> str:
    m = _PKG_NAME_RE.match(spec or "")
    if not m:
        return ""
    return re.sub(r"[-_.]+", "-", m.group(1)).lower()


def resolve_base_python() -> tuple[str, str]:
    """Select the most PyPI-compatible local Python interpreter (preferring 3.12 on Windows)."""
    if sys.version_info[:2] == (3, 12):
        return sys.executable, "py312"

    py_launcher = shutil.which("py")
    if py_launcher:
        for tag, label in (("3.12", "py312"), ("3.13", "py313"), ("3.11", "py311")):
            try:
                proc = subprocess.run(
                    [py_launcher, f"-{tag}", "-c", "import sys; print(sys.executable)"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                )
                cand = (proc.stdout or "").strip().splitlines()[-1].strip() if proc.returncode == 0 else ""
                if cand and Path(cand).is_file():
                    return cand, label
            except Exception:
                continue

    for exe_name, label in (("python3.12", "py312"), ("python3.13", "py313"), ("python3.11", "py311")):
        found = shutil.which(exe_name)
        if found:
            return found, label

    return sys.executable, f"py{sys.version_info.major}{sys.version_info.minor}"


def _clean_req_line(line: str) -> str:
    text = line.strip()
    if not text or text.startswith("#"):
        return ""
    # Strip trailing inline comments preceded by whitespace.
    text = re.sub(r"\s+#.*$", "", text).strip()
    if not text:
        return ""
    if text.startswith(("-e ", "--editable", "-c ", "--constraint", "--index-url", "--extra-index-url", "--find-links", "--trusted-host", "--only-binary", "--no-binary", "http://", "https://", "git+", "file:")):
        return ""
    if text in (".", "./"):
        return ""
    return text


def _read_requirements_txt(req_file: Path, repo_root: Path, seen_files: set[Path]) -> list[str]:
    resolved = req_file.resolve()
    if not resolved.is_file() or not resolved.is_relative_to(repo_root) or resolved in seen_files:
        return []
    seen_files.add(resolved)
    specs: list[str] = []
    for raw_line in resolved.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("-r ", "--requirement ")):
            nested_rel = line.split(None, 1)[1].strip()
            specs.extend(_read_requirements_txt(resolved.parent / nested_rel, repo_root, seen_files))
            continue
        cleaned = _clean_req_line(line)
        if cleaned:
            specs.append(cleaned)
    return specs


def _expand_dep_group(
    groups: dict[str, object],
    name: str,
    seen_groups: set[str],
) -> list[str]:
    if name in seen_groups or name not in groups:
        return []
    seen_groups.add(name)
    entries = groups.get(name)
    if not isinstance(entries, list):
        return []
    out: list[str] = []
    for item in entries:
        if isinstance(item, str):
            cleaned = _clean_req_line(item)
            if cleaned:
                out.append(cleaned)
        elif isinstance(item, dict) and isinstance(item.get("include-group"), str):
            out.extend(_expand_dep_group(groups, item["include-group"], seen_groups))
    return out


def _poetry_spec(pkg_name: str, val: object) -> str:
    """Convert a [tool.poetry.*] dependency entry into a pip-compatible requirement string."""
    clean_pkg = (pkg_name or "").strip()
    if not clean_pkg or clean_pkg.lower() == "python":
        return ""
    extras_suffix = ""
    raw_ver = ""
    if isinstance(val, str):
        raw_ver = val.strip()
    elif isinstance(val, dict):
        if val.get("path") or val.get("git") or val.get("url"):
            return ""
        extras = val.get("extras")
        if isinstance(extras, list) and extras:
            clean_ex = [str(e).strip() for e in extras if isinstance(e, str) and e.strip()]
            if clean_ex:
                extras_suffix = "[" + ",".join(clean_ex) + "]"
        if isinstance(val.get("version"), str):
            raw_ver = val["version"].strip()
    if not raw_ver or raw_ver == "*":
        return f"{clean_pkg}{extras_suffix}"
    # Pip does not accept Poetry's ^ or ~ specifiers directly; translate clean bounds or keep package name.
    if raw_ver.startswith(("^", "~")):
        ver_body = raw_ver.lstrip("^~= ").strip()
        if ver_body and re.fullmatch(r"[0-9][0-9A-Za-z._*]*", ver_body):
            return f"{clean_pkg}{extras_suffix}>={ver_body}"
        return f"{clean_pkg}{extras_suffix}"
    if raw_ver[0].isdigit():
        return f"{clean_pkg}{extras_suffix}=={raw_ver}"
    if re.fullmatch(r"[><=!,0-9A-Za-z._*\s-]+", raw_ver):
        return f"{clean_pkg}{extras_suffix}{raw_ver.replace(' ', '')}"
    return f"{clean_pkg}{extras_suffix}"


def _extract_setup_py_ast(setup_path: Path) -> tuple[str, list[str], list[str]]:
    """Extract literal name, install_requires, and test/dev extras_require from setup.py via AST only."""
    try:
        tree = ast.parse(setup_path.read_text(encoding="utf-8-sig", errors="replace"))
    except Exception:
        return "", [], []

    assignments: dict[str, object] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                assignments[node.targets[0].id] = ast.literal_eval(node.value)
            except Exception:
                pass

    def _eval_arg(val_node: ast.AST) -> object:
        if isinstance(val_node, ast.Name) and val_node.id in assignments:
            return assignments[val_node.id]
        return ast.literal_eval(val_node)

    pkg_name = ""
    core: list[str] = []
    extra: list[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func_name = (
            node.func.id
            if isinstance(node.func, ast.Name)
            else (node.func.attr if isinstance(node.func, ast.Attribute) else "")
        )
        if func_name != "setup":
            continue
        for kw in node.keywords:
            if kw.arg == "name":
                try:
                    val = _eval_arg(kw.value)
                    if isinstance(val, str):
                        pkg_name = val.strip()
                except Exception:
                    pass
            elif kw.arg == "install_requires":
                try:
                    val = _eval_arg(kw.value)
                    if isinstance(val, (list, tuple)):
                        for item in val:
                            if isinstance(item, str):
                                cleaned = _clean_req_line(item)
                                if cleaned:
                                    core.append(cleaned)
                except Exception:
                    pass
            elif kw.arg == "extras_require":
                try:
                    val = _eval_arg(kw.value)
                    if isinstance(val, dict):
                        for key in ("test", "tests", "testing", "dev"):
                            grp = val.get(key)
                            if isinstance(grp, (list, tuple)):
                                for item in grp:
                                    if isinstance(item, str):
                                        cleaned = _clean_req_line(item)
                                        if cleaned:
                                            extra.append(cleaned)
                except Exception:
                    pass
    return pkg_name, core, extra


def extract_repo_requirements(repo_dir: str | Path) -> tuple[list[str], list[str]]:
    """Extract (core_specs, test_extra_specs) deterministically from repo manifests without running setup.py."""
    root = Path(repo_dir).resolve()
    core_specs: list[str] = []
    extra_specs: list[str] = []
    seen_req_files: set[Path] = set()
    self_pkg_names: set[str] = set()

    # 1. requirements*.txt (excluding docs requirements to avoid heavy doc toolchains)
    req_candidates = [
        root / "requirements.txt",
        root / "requirements" / "base.txt",
        root / "requirements" / "prod.txt",
    ]
    test_req_candidates = [
        root / "requirements-test.txt",
        root / "requirements-tests.txt",
        root / "requirements-dev.txt",
        root / "requirements-ci.txt",
        root / "requirements_dev.txt",
        root / "requirements_test.txt",
        root / "test-requirements.txt",
        root / "dev-requirements.txt",
        root / "requirements" / "test.txt",
        root / "requirements" / "tests.txt",
        root / "requirements" / "testing.txt",
        root / "requirements" / "dev.txt",
    ]
    for path in req_candidates:
        core_specs.extend(_read_requirements_txt(path, root, seen_req_files))
    for path in test_req_candidates:
        extra_specs.extend(_read_requirements_txt(path, root, seen_req_files))

    # 2. pyproject.toml (PEP 621 + PEP 735 dependency-groups + Poetry)
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        try:
            data = tomllib.loads(pyproject.read_text(encoding="utf-8-sig", errors="replace"))
        except Exception:
            data = {}
        proj = data.get("project") if isinstance(data.get("project"), dict) else {}
        if isinstance(proj.get("name"), str) and proj["name"].strip():
            self_pkg_names.add(_norm_pkg_name(proj["name"]))
        deps = proj.get("dependencies")
        if isinstance(deps, list):
            for spec in deps:
                if isinstance(spec, str):
                    cleaned = _clean_req_line(spec)
                    if cleaned:
                        core_specs.append(cleaned)

        opt_deps = proj.get("optional-dependencies")
        if isinstance(opt_deps, dict):
            for key in ("standard", "test", "tests", "testing", "dev", "ci"):
                group_list = opt_deps.get(key)
                if isinstance(group_list, list):
                    for spec in group_list:
                        if isinstance(spec, str):
                            cleaned = _clean_req_line(spec)
                            if cleaned:
                                extra_specs.append(cleaned)

        dep_groups = data.get("dependency-groups")
        if isinstance(dep_groups, dict):
            target_groups = [k for k in ("tests", "test", "testing") if k in dep_groups]
            if not target_groups and "dev" in dep_groups:
                target_groups = ["dev"]
            seen_g: set[str] = set()
            for gname in target_groups:
                extra_specs.extend(_expand_dep_group(dep_groups, gname, seen_g))

        poetry = (data.get("tool") or {}).get("poetry") if isinstance(data.get("tool"), dict) else None
        if isinstance(poetry, dict):
            if isinstance(poetry.get("name"), str) and poetry["name"].strip():
                self_pkg_names.add(_norm_pkg_name(poetry["name"]))
            if isinstance(poetry.get("dependencies"), dict):
                for pkg_k, spec_v in poetry["dependencies"].items():
                    ps = _poetry_spec(str(pkg_k), spec_v)
                    if ps:
                        core_specs.append(ps)
            if isinstance(poetry.get("dev-dependencies"), dict):
                for pkg_k, spec_v in poetry["dev-dependencies"].items():
                    ps = _poetry_spec(str(pkg_k), spec_v)
                    if ps:
                        extra_specs.append(ps)
            groups_tbl = poetry.get("group")
            if isinstance(groups_tbl, dict):
                for grp_key in ("test", "tests", "testing", "dev"):
                    grp_deps = (groups_tbl.get(grp_key) or {}).get("dependencies") if isinstance(groups_tbl.get(grp_key), dict) else None
                    if isinstance(grp_deps, dict):
                        for pkg_k, spec_v in grp_deps.items():
                            ps = _poetry_spec(str(pkg_k), spec_v)
                            if ps:
                                extra_specs.append(ps)

    # 3. setup.cfg
    setup_cfg = root / "setup.cfg"
    if setup_cfg.is_file():
        cp = configparser.ConfigParser()
        try:
            cp.read_string(setup_cfg.read_text(encoding="utf-8-sig", errors="replace"))
            if cp.has_option("metadata", "name"):
                self_pkg_names.add(_norm_pkg_name(cp.get("metadata", "name")))
            if cp.has_option("options", "install_requires"):
                for line in cp.get("options", "install_requires").splitlines():
                    cleaned = _clean_req_line(line)
                    if cleaned:
                        core_specs.append(cleaned)
            if cp.has_section("options.extras_require"):
                for key in ("test", "tests", "testing", "dev"):
                    if cp.has_option("options.extras_require", key):
                        for line in cp.get("options.extras_require", key).splitlines():
                            cleaned = _clean_req_line(line)
                            if cleaned:
                                extra_specs.append(cleaned)
        except Exception:
            pass

    # 4. Safe static AST parsing of setup.py (never executes untrusted setup.py)
    setup_py = root / "setup.py"
    if setup_py.is_file():
        sp_name, sp_core, sp_extra = _extract_setup_py_ast(setup_py)
        if sp_name:
            self_pkg_names.add(_norm_pkg_name(sp_name))
        core_specs.extend(sp_core)
        extra_specs.extend(sp_extra)

    def _dedup(items: list[str], already: set[str]) -> list[str]:
        out: list[str] = []
        for item in items:
            norm = _norm_pkg_name(item)
            if not norm or norm in self_pkg_names:
                continue
            # Keep exact spec string unique; prefer the earlier constraint per package if duplicated cleanly.
            key = item.strip()
            if key not in already:
                already.add(key)
                out.append(key)
        return out

    seen_specs: set[str] = set()
    clean_core = _dedup(core_specs, seen_specs)
    clean_extra = _dedup(extra_specs, seen_specs)
    return clean_core, clean_extra


def resolve_packages_for_modules(module_names: list[str]) -> list[str]:
    """Convert missing import module names or plugin config clues into PyPI package names."""
    resolved: list[str] = []
    for raw in module_names:
        mod = (raw or "").strip()
        if not mod:
            continue
        top = mod.split(".", 1)[0]
        if top in sys.stdlib_module_names:
            continue
        pkg = _MODULE_TO_PACKAGE.get(mod) or _MODULE_TO_PACKAGE.get(top) or top.replace("_", "-")
        if pkg and pkg not in resolved:
            resolved.append(pkg)
    return resolved


def _prune_old_caches(root: Path) -> None:
    entries: list[tuple[float, Path]] = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        marker = child / ".aegis_last_used"
        try:
            ts = marker.stat().st_mtime if marker.is_file() else child.stat().st_mtime
        except OSError:
            ts = 0.0
        entries.append((ts, child))
    if len(entries) <= MAX_CACHED_ENVS:
        return
    entries.sort(key=lambda item: item[0], reverse=True)
    for _, stale_dir in entries[MAX_CACHED_ENVS:]:
        shutil.rmtree(stale_dir, ignore_errors=True)


def _get_lock_for_key(cache_key: str) -> threading.Lock:
    with _LOCKS_GUARD:
        lock = _ENV_CREATE_LOCKS.get(cache_key)
        if lock is None:
            lock = threading.Lock()
            _ENV_CREATE_LOCKS[cache_key] = lock
        return lock


def _run_pip_install(
    venv_python: Path,
    specs: list[str],
    safe_env: dict[str, str],
) -> tuple[bool, str]:
    if not specs:
        return True, ""
    cmd = [
        str(venv_python),
        "-m",
        "pip",
        "install",
        "--prefer-binary",
        "--no-input",
        "--disable-pip-version-check",
        "-q",
        *specs,
    ]
    try:
        proc = subprocess.run(
            cmd,
            env=safe_env,
            capture_output=True,
            text=True,
            timeout=PIP_INSTALL_TIMEOUT_S,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        return proc.returncode == 0, out
    except subprocess.TimeoutExpired:
        return False, f"pip install timed out after {PIP_INSTALL_TIMEOUT_S}s"


def _touch_last_used(venv_dir: Path) -> None:
    try:
        (venv_dir / ".aegis_last_used").write_text(str(time.time()), encoding="utf-8")
    except OSError:
        pass


def _install_with_resilience(
    venv_python: Path,
    specs: list[str],
    safe_env: dict[str, str],
) -> tuple[list[str], list[str]]:
    """Install specs in batch, falling back to per-package resilience if any non-critical wheel fails."""
    if not specs:
        return [], []
    ok, _ = _run_pip_install(venv_python, specs, safe_env)
    if ok:
        return list(specs), []

    installed: list[str] = []
    failed: list[str] = []
    for spec in specs:
        pkg_ok, _ = _run_pip_install(venv_python, [spec], safe_env)
        if pkg_ok:
            installed.append(spec)
        else:
            failed.append(spec)
    return installed, failed


def provision_repo_environment(
    repo_dir: str | Path,
    *,
    extra_packages: list[str] | None = None,
) -> dict[str, str | int | list[str] | bool]:
    """Create or reuse an isolated cached Python virtualenv for repo_dir dependencies.

    Returns dict containing python_executable, env_cache_key, status ('SKIPPED'|'CACHE_HIT'|'INSTALLED'|'FAILED'),
    installed_count, failed_packages, and summary.
    """
    core_specs, extra_specs = extract_repo_requirements(repo_dir)
    dyn_specs = [s.strip() for s in (extra_packages or []) if s and s.strip()]
    all_specs: list[str] = []
    seen_all: set[str] = set()
    for spec in [*core_specs, *extra_specs, *dyn_specs]:
        if spec not in seen_all:
            seen_all.add(spec)
            all_specs.append(spec)

    if not all_specs:
        return {
            "python_executable": "",
            "env_cache_key": "",
            "status": "SKIPPED",
            "installed_count": 0,
            "failed_packages": [],
            "summary": "Pure standard-library / zero-external-dep workspace",
        }

    # Ensure pytest + pytest-timeout exist cleanly inside cached env alongside repo packages.
    has_pytest = any(_norm_pkg_name(s) == "pytest" for s in all_specs)
    install_list = list(all_specs) if has_pytest else ["pytest", *all_specs]

    base_py, py_tag = resolve_base_python()
    digest_input = f"{py_tag}\n" + "\n".join(sorted(install_list))
    cache_key = f"{py_tag}_{hashlib.sha256(digest_input.encode('utf-8')).hexdigest()[:16]}"

    cache_root = _env_cache_root()
    venv_dir = (cache_root / cache_key).resolve()
    if not venv_dir.is_relative_to(cache_root):
        raise ValueError("Unsafe env_cache directory.")

    lock = _get_lock_for_key(cache_key)
    with lock:
        venv_py = _venv_python_path(venv_dir)
        ready_marker = venv_dir / ".aegis_ready"
        if ready_marker.is_file() and venv_py.is_file():
            _touch_last_used(venv_dir)
            return {
                "python_executable": str(venv_py),
                "env_cache_key": cache_key,
                "status": "CACHE_HIT",
                "installed_count": len(install_list),
                "failed_packages": [],
                "summary": f"Reused cached {py_tag} virtualenv ({len(install_list)} packages)",
            }

        safe_env = _sanitized_env()
        if not venv_py.is_file():
            shutil.rmtree(venv_dir, ignore_errors=True)
            proc = subprocess.run(
                [base_py, "-m", "venv", str(venv_dir)],
                env=safe_env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            if proc.returncode != 0 or not venv_py.is_file():
                err = (proc.stderr or proc.stdout or "venv creation failed").strip()[:180]
                return {
                    "python_executable": "",
                    "env_cache_key": cache_key,
                    "status": "FAILED",
                    "installed_count": 0,
                    "failed_packages": install_list,
                    "summary": f"Failed creating isolated {py_tag} venv: {err}",
                }

        # Install core dependencies + pytest first, then optional/test extras.
        pytest_spec = next((s for s in install_list if _norm_pkg_name(s) == "pytest"), "pytest")
        tier1: list[str] = [pytest_spec]
        for s in core_specs:
            if s not in tier1:
                tier1.append(s)
        tier1_set = set(tier1)
        tier2 = [s for s in [*extra_specs, *dyn_specs] if s not in tier1_set]

        inst1, fail1 = _install_with_resilience(venv_py, tier1, safe_env)
        inst2, fail2 = _install_with_resilience(venv_py, tier2, safe_env)
        installed_all = inst1 + inst2
        failed_all = fail1 + fail2

        if "pytest" in failed_all:
            return {
                "python_executable": "",
                "env_cache_key": cache_key,
                "status": "FAILED",
                "installed_count": len(installed_all),
                "failed_packages": failed_all,
                "summary": "Failed installing pytest inside isolated virtualenv",
            }

        ready_marker.write_text(f"{py_tag}\n" + "\n".join(installed_all), encoding="utf-8")
        _touch_last_used(venv_dir)
        _prune_old_caches(cache_root)

        note = (
            f" ({len(failed_all)} skipped: {', '.join(failed_all[:3])})"
            if failed_all
            else ""
        )
        return {
            "python_executable": str(venv_py),
            "env_cache_key": cache_key,
            "status": "INSTALLED",
            "installed_count": len(installed_all),
            "failed_packages": failed_all,
            "summary": f"Provisioned isolated {py_tag} env ({len(installed_all)} packages){note}",
        }


def install_packages_into_env(
    python_executable: str,
    packages: list[str],
) -> tuple[bool, list[str]]:
    """Install additional missing packages into an already-provisioned cached virtualenv."""
    clean = [p.strip() for p in packages if p and p.strip()]
    if not clean or not python_executable:
        return False, []
    py_path = Path(python_executable).resolve()
    cache_root = _env_cache_root()
    if not py_path.is_file() or not py_path.is_relative_to(cache_root):
        return False, []

    venv_dir = py_path.parent.parent
    lock = _get_lock_for_key(venv_dir.name)
    with lock:
        installed, _ = _install_with_resilience(py_path, clean, _sanitized_env())
        _touch_last_used(venv_dir)
        return bool(installed), installed
