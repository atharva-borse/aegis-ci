import ast
import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, TypeVar

from dotenv import load_dotenv
from google import genai
from google.genai import _interactions_errors as interactions_errors
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel

from agent.engine import InterruptSignal
from agent.env_manager import (
    install_packages_into_env,
    is_dep_install_allowed,
    provision_repo_environment,
    resolve_packages_for_modules,
)
from agent.memory import recall_similar_fixes, save_learned_fix
from agent.schemas import (
    AdversarialAudit,
    BugHuntTests,
    CombinedResearchDossier,
    DeepResearchDossier,
    FixProposal,
    TargetSelection,
    TraceEvent,
    TriageReport,
)
from agent.state import AgentState
from agent.tools import (
    SKIP_DIRS,
    hash_test_files,
    is_test_file,
    list_repo_files,
    read_repo_file,
)
from agent.user_store import (
    generate_research_id,
    is_valid_user_id,
    recall_user_fixes,
    save_deep_research,
)
from agent.self_upgrade import (
    auto_apply_runtime_solution,
    classify_and_record_failure,
    record_anti_pattern,
    record_escalation_recovery,
    record_rule_hit,
    search_anti_patterns,
    search_learned_patterns,
    upsert_learned_pattern,
)

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODELS = [
    m
    for m in (os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite"),)
    if m and m != MODEL_NAME
]
_MINIMAL_THINKING_MODELS = {
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
}
_CLIENT_CACHE: dict[tuple[str, int], genai.Client] = {}
_MODEL_COOLDOWN_UNTIL: dict[str, float] = {}
_CACHE_LOCK = threading.Lock()
SchemaT = TypeVar("SchemaT", bound=BaseModel)


def _make_trace(node: str, status: str, start: float, summary: str) -> dict[str, Any]:
    """Create a serialized TraceEvent with elapsed milliseconds."""
    latency_ms = int((time.perf_counter() - start) * 1000)
    return TraceEvent(
        node=node,
        status=status,
        latency_ms=latency_ms,
        summary=summary,
    ).model_dump()


def _repo_root(state: AgentState) -> Path:
    return Path(state.get("repo_dir") or ".").resolve()


def _is_project_root(repo_dir: Path) -> bool:
    return repo_dir == Path(".").resolve()


def _has_pytest_testpaths(cwd: Path) -> bool:
    """Return True when root config explicitly scopes pytest via testpaths."""
    for cfg_name in ("pyproject.toml", "pytest.ini", "setup.cfg"):
        cfg_path = cwd / cfg_name
        if not cfg_path.is_file():
            continue
        try:
            content = cfg_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if re.search(r"(?m)^\s*testpaths\s*=", content):
            return True
    return False


def _has_colliding_subsuites(repo_dir: Path) -> bool:
    """Return True if multiple standalone non-package folders reuse the same test/source filename."""
    py_files = list_repo_files(repo_dir)
    test_dirs: dict[str, set[str]] = {}
    src_stems_per_dir: dict[str, set[str]] = {}
    seen_test_names: set[str] = set()
    duplicate_test_names = False

    for rel in py_files:
        p = Path(rel)
        parent = p.parent.as_posix()
        if is_test_file(rel):
            if p.name in seen_test_names:
                duplicate_test_names = True
            seen_test_names.add(p.name)
            test_dirs.setdefault(parent, set()).add(p.name)
        elif p.name != "__init__.py":
            src_stems_per_dir.setdefault(parent, set()).add(p.name)

    if len(test_dirs) < 2:
        return False
    if duplicate_test_names:
        return True
    # Also detect colliding local modules (e.g. multiple sibling folders each having solution.py)
    seen_src: set[str] = set()
    for parent in test_dirs:
        for fname in src_stems_per_dir.get(parent, ()):
            if fname in seen_src:
                return True
            seen_src.add(fname)
    return False


def _matching_subsuite_tests(repo_dir: Path, target_rel: str) -> list[str]:
    """Return test files inside the same folder as target_rel when colliding sub-suites exist."""
    if not target_rel or not _has_colliding_subsuites(repo_dir):
        return []
    target_parent = Path(target_rel).parent.as_posix()
    return [
        rel
        for rel in list_repo_files(repo_dir)
        if is_test_file(rel) and Path(rel).parent.as_posix() == target_parent
    ]


def _resolve_local_module_paths(search_root: Path, output: str) -> list[Path]:
    """Locate nested local Python module directories for Import Alias Shim resolution."""
    if (search_root / "server.py").is_file() and (search_root / "agent" / "nodes.py").is_file():
        return []
    missing = re.findall(r"No module named ['\"]([^'\"]+)['\"]", output or "")
    if not missing:
        return []
    all_files = list_repo_files(search_root)
    paths: list[Path] = []
    for mod_name in missing:
        top_pkg = mod_name.split(".", 1)[0]
        if not top_pkg or top_pkg in sys.stdlib_module_names:
            continue
        for rel in all_files:
            p = Path(rel)
            cand_parent: Path | None = None
            if p.stem == top_pkg and p.suffix == ".py":
                cand_parent = (search_root / rel).parent.resolve()
            elif p.name == "__init__.py" and p.parent.name == top_pkg:
                cand_parent = (search_root / rel).parent.parent.resolve()
            if cand_parent and cand_parent not in paths:
                paths.append(cand_parent)
    return paths


def _run_pytest_once_in_dir(
    run_cwd: Path,
    extra_py_paths: list[Path],
    test_targets: list[str] | None,
    safe_env: dict[str, str],
    maxfail: int | None = None,
    extra_args: list[str] | None = None,
    python_executable: str | None = None,
) -> tuple[bool, str]:
    py_bin = python_executable or sys.executable
    cmd = [py_bin, "-m", "pytest", "-rfE"]
    if maxfail:
        cmd.append(f"--maxfail={maxfail}")
    if extra_args:
        cmd.extend(extra_args)
    if test_targets:
        cmd.extend(test_targets)

    run_env = dict(safe_env)
    py_parts = [str(p) for p in extra_py_paths]
    existing_pp = run_env.get("PYTHONPATH")
    if existing_pp:
        py_parts.append(existing_pp)
    run_env["PYTHONPATH"] = os.pathsep.join(py_parts)

    def _invoke(
        disable_plugins: bool,
        override_warnings: bool = False,
        py_override: str | None = None,
        no_conftest: bool = False,
        clear_addopts: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        env_copy = dict(run_env)
        if py_override:
            env_copy["PYTHONPATH"] = py_override
        if disable_plugins:
            env_copy["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        run_cmd = list(cmd)
        if override_warnings:
            run_cmd.extend(["-o", "filterwarnings=default"])
        if clear_addopts:
            run_cmd.extend(["-o", "addopts="])
        if no_conftest:
            run_cmd.append("--noconftest")
        return subprocess.run(
            run_cmd,
            cwd=str(run_cwd),
            env=env_copy,
            capture_output=True,
            text=True,
            timeout=35 if python_executable else 22,
        )

    try:
        result = _invoke(disable_plugins=True)
        output = (result.stdout + "\n" + result.stderr).strip()
        if result.returncode != 0 and any(
            marker in output
            for marker in (
                "async def functions are not natively supported",
                "fixture 'anyio_backend' not found",
                "Unknown config option",
                "unrecognized arguments:",
            )
        ):
            record_rule_hit("ASYNC_AND_FIXTURE_RECOVERY")
            result = _invoke(disable_plugins=False)
            output = (result.stdout + "\n" + result.stderr).strip()
            if result.returncode == 0:
                auto_apply_runtime_solution(
                    rule_id="ASYNC_AND_FIXTURE_RECOVERY",
                    error_signature="PluginAutoloadRecovery",
                    root_cause="Required installed pytest plugin autoloading for async/config markers",
                    verified_diff="Re-ran pytest with plugin autoload enabled cleanly",
                )
        if result.returncode != 0 and (
            "unrecognized arguments:" in output or "Unknown config option" in output
        ):
            add_res = _invoke(disable_plugins=True, clear_addopts=True)
            add_out = (add_res.stdout + "\n" + add_res.stderr).strip()
            if "unrecognized arguments:" not in add_out:
                record_rule_hit("PYTEST_COMPAT_SHIM")
                result = add_res
                output = add_out
                if result.returncode == 0:
                    auto_apply_runtime_solution(
                        rule_id="PYTEST_COMPAT_SHIM",
                        error_signature="OptionalAddoptsStripped",
                        root_cause="pyproject/pytest addopts referenced uninstalled optional plugin flags",
                        verified_diff="Re-ran pytest cleanly with -o addopts=",
                    )
        if result.returncode != 0 and "Failed to import filter module" in output:
            result = _invoke(disable_plugins=False, override_warnings=True)
            output = (result.stdout + "\n" + result.stderr).strip()
        if result.returncode != 0 and (
            "PluginValidationError" in output
            or "pytest_collect_file" in output
            or "unknown hook" in output.lower()
        ):
            nc_result = _invoke(disable_plugins=True, no_conftest=True)
            nc_out = (nc_result.stdout + "\n" + nc_result.stderr).strip()
            if nc_result.returncode == 0 or (
                "PluginValidationError" not in nc_out and "fixture '" not in nc_out
            ):
                record_rule_hit("PYTEST_COMPAT_SHIM")
                result = nc_result
                output = nc_out
                if result.returncode == 0:
                    auto_apply_runtime_solution(
                        rule_id="PYTEST_COMPAT_SHIM",
                        error_signature="LegacyConftestCompat",
                        root_cause="Legacy conftest hook blocked pytest collection under modern pytest",
                        verified_diff="Recovered unit test execution with --noconftest compatibility shim",
                    )
        if result.returncode != 0 and "No module named" in output:
            shim_root = next((p for p in reversed(extra_py_paths) if p.is_dir()), run_cwd)
            shim_dirs = [
                p for p in _resolve_local_module_paths(shim_root, output)
                if str(p) not in py_parts
            ]
            if shim_dirs:
                shim_pp = os.pathsep.join([*(str(p) for p in shim_dirs), *py_parts])
                record_rule_hit("IMPORT_ALIAS_SHIM")
                result = _invoke(disable_plugins=True, py_override=shim_pp)
                output = (result.stdout + "\n" + result.stderr).strip()
                if result.returncode == 0:
                    auto_apply_runtime_solution(
                        rule_id="IMPORT_ALIAS_SHIM",
                        error_signature="LocalPackagePathShim",
                        root_cause="Nested package root missing from default PYTHONPATH",
                        verified_diff="Injected isolated local package parent into subprocess PYTHONPATH",
                    )
    except subprocess.TimeoutExpired:
        limit_s = 35 if python_executable else 22
        return (
            False,
            f"Pytest execution timed out after {limit_s} seconds.",
        )
    return result.returncode == 0, output


def _run_pytest(
    cwd: Path,
    test_targets: list[str] | None = None,
    maxfail: int | None = None,
    python_executable: str | None = None,
) -> tuple[bool, str]:
    """Run pytest inside cwd with secrets stripped, src/ PYTHONPATH, and colliding-folder isolation."""
    safe_env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("GEMINI_API_KEY", "GOOGLE_API_KEY")
    }
    base_py_paths = [cwd]
    for sub_name in ("src", "app", "backend", "lib", "source"):
        sub_path = cwd / sub_name
        if sub_path.is_dir() and not (sub_path / "__init__.py").is_file():
            base_py_paths.insert(0, sub_path)

    if test_targets:
        parents = {(cwd / t).resolve().parent for t in test_targets}
        if len(parents) == 1:
            sub_dir = next(iter(parents))
            if sub_dir != cwd.resolve() and _has_colliding_subsuites(cwd):
                rel_targets = [Path(t).name for t in test_targets]
                extra = [sub_dir]
                if sub_dir.name in ("test", "tests") and sub_dir.parent != cwd.resolve():
                    extra.append(sub_dir.parent)
                return _run_pytest_once_in_dir(
                    sub_dir,
                    [*extra, *base_py_paths],
                    rel_targets,
                    safe_env,
                    maxfail=maxfail,
                    python_executable=python_executable,
                )
        return _run_pytest_once_in_dir(
            cwd,
            base_py_paths,
            test_targets,
            safe_env,
            maxfail=maxfail,
            python_executable=python_executable,
        )

    if _has_pytest_testpaths(cwd):
        ok, output = _run_pytest_once_in_dir(
            cwd,
            base_py_paths,
            None,
            safe_env,
            maxfail=maxfail,
            python_executable=python_executable,
        )
        if ok or "import file mismatch" not in output:
            return ok, output

    if _has_colliding_subsuites(cwd):
        grouped: dict[str, list[str]] = {}
        for rel in list_repo_files(cwd):
            if is_test_file(rel):
                grouped.setdefault(Path(rel).parent.as_posix(), []).append(Path(rel).name)
        if len(grouped) > 12:
            ok, output = _run_pytest_once_in_dir(
                cwd,
                base_py_paths,
                None,
                safe_env,
                maxfail=maxfail,
                extra_args=["--import-mode=importlib"],
                python_executable=python_executable,
            )
            if ok or "import file mismatch" not in output:
                return ok, output

        all_ok = True
        sections: list[str] = []
        loop_start = time.monotonic()
        for folder, names in sorted(grouped.items()):
            sub_dir = (cwd / folder).resolve()
            extra = [sub_dir]
            if sub_dir.name in ("test", "tests") and sub_dir.parent != cwd.resolve():
                extra.append(sub_dir.parent)
            ok, out = _run_pytest_once_in_dir(
                sub_dir,
                [*extra, *base_py_paths],
                names,
                safe_env,
                maxfail=maxfail,
                python_executable=python_executable,
            )
            if not ok:
                all_ok = False
            sections.append(f"=== {folder} ===\n{out}")
            if maxfail and not ok and (len(sections) >= maxfail or "No module named" in out):
                break
            if (time.monotonic() - loop_start) > 45.0:
                all_ok = False
                sections.append("=== timeout ===\nSubsuite verification exceeded 45s budget.")
                break
        return all_ok, "\n\n".join(sections)

    ok, output = _run_pytest_once_in_dir(
        cwd,
        base_py_paths,
        None,
        safe_env,
        maxfail=maxfail,
        python_executable=python_executable,
    )
    if not ok and "import file mismatch" in output:
        grouped = {}
        for rel in list_repo_files(cwd):
            if is_test_file(rel):
                grouped.setdefault(Path(rel).parent.as_posix(), []).append(Path(rel).name)
        if len(grouped) > 1:
            all_ok = True
            sections = []
            loop_start = time.monotonic()
            for folder, names in sorted(grouped.items()):
                sub_dir = (cwd / folder).resolve()
                sub_ok, sub_out = _run_pytest_once_in_dir(
                    sub_dir,
                    [sub_dir, *base_py_paths],
                    names,
                    safe_env,
                    maxfail=maxfail,
                    python_executable=python_executable,
                )
                if not sub_ok:
                    all_ok = False
                sections.append(f"=== {folder} ===\n{sub_out}")
                if maxfail and not sub_ok and (len(sections) >= maxfail or "No module named" in sub_out):
                    break
                if (time.monotonic() - loop_start) > 45.0:
                    all_ok = False
                    sections.append("=== timeout ===\nSubsuite verification exceeded 45s budget.")
                    break
            return all_ok, "\n\n".join(sections)
    return ok, output


def _extract_triage_report(
    suspected_file: str,
    passed: bool,
    ci_logs: str,
) -> TriageReport:
    """Parse failing test names and primary error type from pytest output."""
    if passed:
        return TriageReport(
            failing_tests=[],
            error_type="NONE",
            error_summary="All tests passed during triage.",
            suspected_file=suspected_file,
        )

    norm_logs = ci_logs.replace("\\", "/")
    failing_tests = re.findall(r"^(?:FAILED|ERROR)\s+([^\s]+)", norm_logs, flags=re.MULTILINE)
    error_match = re.search(
        r"^E\s+([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception)):",
        norm_logs,
        flags=re.MULTILINE,
    )
    if "Failed: DID NOT RAISE" in norm_logs:
        error_type = "MissingException"
    elif error_match:
        error_type = error_match.group(1)
    elif "AssertionError" in norm_logs:
        error_type = "AssertionError"
    else:
        error_type = "TestFailure"

    missing_mod_match = re.search(
        r"No module named ['\"]([^'\"]+)['\"]",
        norm_logs,
    )
    missing_mod = missing_mod_match.group(1) if missing_mod_match else ""

    summary_line = next(
        (
            line
            for line in reversed(ci_logs.splitlines())
            if "failed" in line.lower() or "error" in line.lower()
        ),
        "pytest reported test failures.",
    )
    if missing_mod:
        summary_line = f"Missing module '{missing_mod}' ({summary_line.strip('= ')})"
    return TriageReport(
        failing_tests=failing_tests,
        error_type=error_type,
        error_summary=summary_line.strip("= "),
        suspected_file=suspected_file,
    )


def _get_client(api_key: str, timeout_ms: int) -> genai.Client:
    """Reuse a persistent HTTPX-backed Gemini client per API key and timeout."""
    cache_key = (api_key, timeout_ms)
    with _CACHE_LOCK:
        client = _CLIENT_CACHE.get(cache_key)
        if client is None:
            client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    timeout=timeout_ms,
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
            _CLIENT_CACHE[cache_key] = client
        return client


def _mark_model_cooldown(model_name: str, seconds: float) -> None:
    with _CACHE_LOCK:
        _MODEL_COOLDOWN_UNTIL[model_name] = time.monotonic() + seconds


def _ordered_models(prefer_deep: bool = False) -> list[str]:
    base_chain = [MODEL_NAME, *FALLBACK_MODELS]
    deduped: list[str] = []
    for name in base_chain:
        if name and name not in deduped:
            deduped.append(name)

    now = time.monotonic()
    with _CACHE_LOCK:
        ready = [m for m in deduped if now >= _MODEL_COOLDOWN_UNTIL.get(m, 0.0)]
        transient_cooled = [
            m
            for m in deduped
            if m not in ready and (_MODEL_COOLDOWN_UNTIL.get(m, 0.0) - now) < 600.0
        ]
    return (ready + transient_cooled) or deduped


def _call_model_once(
    api_key: str,
    model_name: str,
    prompt: str,
    schema_cls: type[SchemaT],
    *,
    thinking_level: str | None = None,
    timeout_ms: int = 18_000,
) -> SchemaT:
    """Call Gemini generate_content with structured JSON schema and optional ThinkingConfig."""
    client = _get_client(api_key, timeout_ms)
    thinking_cfg = (
        types.ThinkingConfig(thinking_level=thinking_level)
        if thinking_level
        else None
    )
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=schema_cls,
        thinking_config=thinking_cfg,
    )
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=config,
    )
    if not response.text:
        raise RuntimeError(f"Model '{model_name}' returned an empty response.")
    return schema_cls.model_validate_json(response.text)


def _is_failover_error(exc: BaseException) -> tuple[bool, float]:
    """Return (should_failover, cooldown_seconds) for rate-limit, missing, or timeout errors."""
    msg = str(exc)
    if isinstance(
        exc,
        (
            interactions_errors.RateLimitError,
            genai_errors.ClientError,
            interactions_errors.NotFoundError,
            interactions_errors.BadRequestError,
        ),
    ):
        status = getattr(exc, "code", None)
        if status == 429 or "429" in msg or "RESOURCE_EXHAUSTED" in msg or isinstance(exc, interactions_errors.RateLimitError):
            return True, 300.0
        if status == 404 or "404" in msg or "NOT_FOUND" in msg or isinstance(exc, interactions_errors.NotFoundError):
            return True, 3600.0
        if status == 400 or "400" in msg or isinstance(exc, interactions_errors.BadRequestError):
            return True, 3600.0
        return False, 0.0

    if (
        isinstance(
            exc,
            (
                genai_errors.ServerError,
                interactions_errors.InternalServerError,
                interactions_errors.APITimeoutError,
                interactions_errors.APIConnectionError,
                TimeoutError,
                OSError,
            ),
        )
        or type(exc).__name__ in ("RemoteProtocolError", "ReadError", "ConnectError", "ValidationError", "JSONDecodeError")
        or "returned an empty response" in msg
        or "DEADLINE_EXCEEDED" in msg
        or "timed out" in msg.lower()
        or "timeout" in type(exc).__name__.lower()
    ):
        return True, 10.0
    return False, 0.0


def _call_gemini_structured(
    api_key: str,
    prompt: str,
    schema_cls: type[SchemaT],
    *,
    prefer_deep: bool = False,
) -> SchemaT:
    """Call the fastest healthy Gemini model with instant zero-sleep failover."""
    chain = _ordered_models(prefer_deep=prefer_deep)
    last_exc: Exception | None = None

    def _try_model(model_name: str, timeout_ms: int) -> SchemaT:
        lvl = (
            "LOW"
            if prefer_deep and model_name in _MINIMAL_THINKING_MODELS
            else ("MINIMAL" if not prefer_deep and model_name in _MINIMAL_THINKING_MODELS else None)
        )
        try:
            return _call_model_once(
                api_key,
                model_name,
                prompt,
                schema_cls,
                thinking_level=lvl,
                timeout_ms=timeout_ms,
            )
        except Exception as exc:
            # If thinking_level isn't supported by a model, retry immediately without it.
            if lvl is not None and "Thinking level" in str(exc):
                return _call_model_once(
                    api_key,
                    model_name,
                    prompt,
                    schema_cls,
                    thinking_level=None,
                    timeout_ms=timeout_ms,
                )
            raise

    for model_name in chain:
        is_primary = model_name == MODEL_NAME
        if prefer_deep or len(prompt) > 6000:
            timeout_ms = 26_000 if is_primary else 14_000
        else:
            timeout_ms = 12_000 if is_primary else 10_000
        try:
            return _try_model(model_name, timeout_ms)
        except Exception as exc:
            last_exc = exc
            should_failover, cooldown_s = _is_failover_error(exc)
            if should_failover:
                _mark_model_cooldown(model_name, cooldown_s)
                continue
            raise

    if last_exc is not None and _is_failover_error(last_exc)[0]:
        retry_models = [MODEL_NAME, *(m for m in FALLBACK_MODELS if m != MODEL_NAME)]
        for idx, delay in enumerate((1.0, 2.0, 4.0)):
            time.sleep(delay)
            candidate = retry_models[idx % len(retry_models)]
            try:
                return _try_model(candidate, 24_000)
            except Exception as retry_exc:
                last_exc = retry_exc
                if not _is_failover_error(retry_exc)[0]:
                    raise

    # Optional cross-model resilience fallback: Anthropic Claude or OpenAI GPT if keys are configured
    fallback_obj = _try_cross_model_structured(prompt, schema_cls)
    if fallback_obj is not None:
        return fallback_obj

    assert last_exc is not None
    raise last_exc


def _try_cross_model_structured(prompt: str, schema_cls: type[SchemaT]) -> SchemaT | None:
    """Optional multi-provider structured fallback (Claude / OpenAI) using stdlib HTTP."""
    schema_json = json.dumps(schema_cls.model_json_schema())
    sys_msg = (
        "Return ONLY valid JSON conforming strictly to this JSON Schema (no markdown fences): "
        + schema_json
    )

    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if anthropic_key:
        try:
            body = json.dumps(
                {
                    "model": os.getenv("ANTHROPIC_MODEL", "claude-3-5-sonnet-latest"),
                    "max_tokens": 4096,
                    "system": sys_msg,
                    "messages": [{"role": "user", "content": prompt[:24000]}],
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=body,
                headers={
                    "x-api-key": anthropic_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = "".join(
                blk.get("text", "") for blk in data.get("content", []) if blk.get("type") == "text"
            ).strip()
            if text:
                return schema_cls.model_validate_json(text)
        except Exception:
            pass

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key:
        try:
            body = json.dumps(
                {
                    "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": sys_msg},
                        {"role": "user", "content": prompt[:24000]},
                    ],
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=body,
                headers={
                    "Authorization": f"Bearer {openai_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=25) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            text = data["choices"][0]["message"]["content"].strip()
            if text:
                return schema_cls.model_validate_json(text)
        except Exception:
            pass
    return None


def _require_api_key() -> str:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_key_here":
        raise RuntimeError(
            "Missing GEMINI_API_KEY. Configure a real API key in .env before running."
        )
    return api_key


def _copy_workspace(repo_dir: Path, dst_dir: Path, state: AgentState) -> None:
    """Copy isolated workspace (or explicit root files) into dst_dir."""
    if _is_project_root(repo_dir):
        for rel in (state["target_file"], state["test_file"]):
            src = repo_dir / rel
            out = dst_dir / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out)
        return

    shutil.copytree(
        repo_dir,
        dst_dir,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns(*SKIP_DIRS),
    )


def _capture_test_hashes(repo_dir: Path, state: AgentState) -> dict[str, str]:
    """Hash test files cleanly for both isolated multi-file repos and root CLI runs."""
    if _is_project_root(repo_dir) and state.get("test_file"):
        test_rel = Path(state["test_file"]).as_posix()
        raw = (repo_dir / test_rel).read_bytes()
        return {test_rel: hashlib.sha256(raw).hexdigest()}
    return hash_test_files(repo_dir)


def _discover_imports(source: str, all_files: set[str]) -> list[str]:
    """Extract local .py file dependencies imported by source (including src/ layouts)."""
    discovered: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return discovered

    for node in ast.walk(tree):
        candidates: list[str] = []
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name.replace(".", "/")
                candidates.extend([mod + ".py", f"src/{mod}.py"])
        elif isinstance(node, ast.ImportFrom) and node.module:
            mod_path = node.module.replace(".", "/")
            candidates.extend([mod_path + ".py", f"src/{mod_path}.py"])
            for alias in node.names:
                candidates.extend(
                    [f"{mod_path}/{alias.name}.py", f"src/{mod_path}/{alias.name}.py"]
                )
        for cand in candidates:
            if cand in all_files and cand not in discovered:
                discovered.append(cand)
    return discovered


def _extract_failing_test_files(ci_logs: str, all_files: set[str]) -> list[str]:
    """Identify failing/errored test file paths from pytest output (Windows-safe)."""
    norm_logs = ci_logs.replace("\\", "/")
    found: list[str] = []

    def _add(cand: str) -> None:
        clean = cand.strip().lstrip("./")
        if clean in all_files and clean not in found:
            found.append(clean)

    for match in re.finditer(
        r"^(?:FAILED|ERROR)\s+([^\s:]+\.py)(?:::|\s|$)",
        norm_logs,
        flags=re.MULTILINE,
    ):
        _add(match.group(1))

    for match in re.finditer(
        r"ERROR\s+collecting\s+([^\s:]+\.py)",
        norm_logs,
    ):
        _add(match.group(1))

    for match in re.finditer(
        r"^([^\s]+\.py)\s+[.FE]*[FE]+",
        norm_logs,
        flags=re.MULTILINE,
    ):
        _add(match.group(1))

    # Search only FAILURES/ERRORS sections so passing test lines above don't win first.
    section_match = re.search(r"=+\s+(?:FAILURES|ERRORS)\s+=+.*", norm_logs, flags=re.DOTALL)
    if section_match:
        failure_section = section_match.group(0)
        for rel in sorted(all_files):
            if is_test_file(rel) and rel in failure_section:
                _add(rel)

    if not found:
        for rel in sorted(all_files):
            if is_test_file(rel) and rel in norm_logs:
                _add(rel)
    return found


def _extract_failing_test_file(ci_logs: str, all_files: set[str]) -> str | None:
    """Identify the primary failing test file path from pytest output."""
    matches = _extract_failing_test_files(ci_logs, all_files)
    return matches[0] if matches else None


def _copy_staged_patches(
    repo_dir: Path,
    dst_dir: Path,
    state: AgentState,
    extra_patches: dict[str, str] | None = None,
) -> None:
    """Copy workspace into dst_dir and overlay any staged/candidate patches cleanly."""
    _copy_workspace(repo_dir, dst_dir, state)
    combined: dict[str, str] = {}
    for rel, code in (state.get("staged_patches") or {}).items():
        combined[rel] = code
    for rel, code in (extra_patches or {}).items():
        combined[rel] = code
    for rel, code in combined.items():
        dst_file = dst_dir / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        dst_file.write_text(code.rstrip() + "\n", encoding="utf-8")


def _build_combined_diff(
    repo_dir: Path,
    patches: dict[str, str],
    fallback_target: str = "",
    fallback_orig: str = "",
) -> str:
    """Build a unified diff covering all patched files relative to original repo_dir."""
    blocks: list[str] = []
    for rel in sorted(patches):
        new_code = patches[rel].rstrip() + "\n"
        orig_path = repo_dir / rel
        if orig_path.is_file():
            orig_code = orig_path.read_text(encoding="utf-8-sig", errors="replace")
        elif rel == fallback_target:
            orig_code = fallback_orig
        else:
            orig_code = ""
        diff = "".join(
            difflib.unified_diff(
                orig_code.splitlines(keepends=True),
                new_code.splitlines(keepends=True),
                fromfile=f"a/{rel}",
                tofile=f"b/{rel}",
            )
        )
        if diff:
            blocks.append(diff)
    return "\n".join(blocks)


def _hunt_relevant_files(
    repo_dir: Path,
    test_rel: str,
    ci_logs: str,
) -> tuple[list[str], list[str]]:
    """Trace imports and traceback references across repo_dir, prioritizing relevant files."""
    all_files = list_repo_files(repo_dir)
    all_set = set(all_files)
    norm_logs = ci_logs.replace("\\", "/")

    queue: list[str] = []
    if test_rel in all_set:
        queue.append(test_rel)
        conftest_cand = (Path(test_rel).parent / "conftest.py").as_posix()
        if conftest_cand in all_set and conftest_cand not in queue:
            queue.append(conftest_cand)
    else:
        for failing_test in _extract_failing_test_files(norm_logs, all_set):
            if failing_test not in queue:
                queue.append(failing_test)

    for rel in all_files:
        if not is_test_file(rel) and rel in norm_logs and rel not in queue:
            queue.append(rel)
    if not queue:
        queue = [f for f in all_files if is_test_file(f)]

    inspected: list[str] = []
    seen: set[str] = set()
    while queue:
        current = queue.pop(0)
        if current in seen or current not in all_set:
            continue
        seen.add(current)
        inspected.append(current)
        content = read_repo_file(repo_dir, current)
        for dep in _discover_imports(content, all_set):
            if dep not in seen:
                queue.append(dep)

    non_test_so_far = [f for f in inspected if not is_test_file(f)]
    if not non_test_so_far or len(all_files) <= 25:
        extra_limit = 15 if len(all_files) > 25 else len(all_files)
        added_extra = 0
        ordered_fallback = sorted(
            (r for r in all_files if not is_test_file(r)),
            key=lambda p: (Path(p).name == "__init__.py", p),
        )
        for rel in ordered_fallback:
            if rel not in seen:
                inspected.append(rel)
                seen.add(rel)
                added_extra += 1
                if added_extra >= extra_limit:
                    break

    non_test_files = [f for f in inspected if not is_test_file(f)]
    return inspected, non_test_files


def _resolve_target_selection(
    raw_choice: str,
    non_test_files: list[str],
    explicit_target: str = "",
) -> str:
    """Resolve a model-selected path to an exact relative path in non_test_files."""
    clean = (raw_choice or "").strip().strip("`'\"").replace("\\", "/").lstrip("./")
    if clean:
        if clean in non_test_files:
            return clean
        if f"src/{clean}" in non_test_files:
            return f"src/{clean}"
        suffix_matches = [f for f in non_test_files if f.endswith("/" + clean)]
        if len(suffix_matches) == 1:
            return suffix_matches[0]
        base = clean.rsplit("/", 1)[-1]
        if base and base != "__init__.py":
            base_matches = [f for f in non_test_files if f.rsplit("/", 1)[-1] == base]
            if len(base_matches) == 1:
                return base_matches[0]

    if explicit_target and explicit_target in non_test_files:
        return explicit_target
    preferred = [f for f in non_test_files if f.rsplit("/", 1)[-1] != "__init__.py"]
    return preferred[0] if preferred else non_test_files[0]


_STDLIB_TEST_IMPORTS = {
    "pytest": "import pytest",
    "datetime": "import datetime",
    "math": "import math",
    "json": "import json",
    "copy": "import copy",
    "random": "import random",
    "time": "import time",
    "re": "import re",
    "decimal": "import decimal",
    "collections": "import collections",
    "itertools": "import itertools",
    "pathlib": "import pathlib",
    "unittest": "import unittest",
    "Decimal": "from decimal import Decimal",
    "Path": "from pathlib import Path",
    "MagicMock": "from unittest.mock import MagicMock",
    "patch": "from unittest.mock import patch",
}


def _inject_missing_test_imports(code_text: str) -> str:
    """Inject missing stdlib/pytest imports referenced in generated test code."""
    try:
        tree = ast.parse(code_text)
    except SyntaxError:
        return code_text

    bound: set[str] = set()
    used: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                bound.add(alias.asname or alias.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            bound.add(node.name)
            for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                bound.add(arg.arg)
        elif isinstance(node, ast.ClassDef):
            bound.add(node.name)
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                bound.add(node.id)
            elif isinstance(node.ctx, ast.Load):
                used.add(node.id)

    additions = [
        stmt
        for name, stmt in _STDLIB_TEST_IMPORTS.items()
        if name in used and name not in bound
    ]
    if not additions:
        return code_text
    return "\n".join(additions) + "\n" + code_text


def _is_generated_test_broken(output: str, test_rel: str) -> bool:
    """Return True if generated test_rel failed due to its own NameError or ImportError."""
    norm = output.replace("\\", "/")
    if test_rel not in norm:
        return False
    if "ImportError: cannot import name" in norm:
        return True
    if re.search(rf"{re.escape(test_rel)}:\d+:\s*NameError\b", norm):
        return True
    return False


def _auto_hunt_generate_tests(
    repo_dir: Path,
    state: AgentState,
    extra_feedback: str = "",
    prefer_deep: bool | None = None,
) -> tuple[str, str, str, bool]:
    """Use Gemini Bug Hunter to detect bugs and generate failing pytest cases when no tests exist."""
    all_py = [rel for rel in list_repo_files(repo_dir) if not is_test_file(rel)]
    if not all_py:
        raise RuntimeError("No Python source files found to audit.")

    # Prioritize substantial implementation modules over empty __init__.py or tiny scripts.
    ordered_py = sorted(
        all_py,
        key=lambda p: (
            Path(p).name == "__init__.py",
            0 if any(seg in p for seg in ("src/", "app/", "agent/", "services/", "utils/", "core/", "models/")) else 1,
            p,
        ),
    )

    # Deterministic 0-LLM fast path when a single pasted file already has a SyntaxError.
    if len(ordered_py) == 1:
        chosen_target = ordered_py[0]
        try:
            ast.parse(read_repo_file(repo_dir, chosen_target))
        except SyntaxError as exc:
            mod_name = Path(chosen_target).with_suffix("").as_posix().replace("/", ".")
            if mod_name.startswith("src."):
                mod_name = mod_name[4:]
            test_rel = f"test_{Path(chosen_target).stem}.py"
            smoke = (
                "import importlib\n\n\n"
                "def test_module_imports():\n"
                f"    importlib.import_module({mod_name!r})\n"
            )
            (repo_dir / test_rel).write_text(smoke, encoding="utf-8")
            return chosen_target, test_rel, f"SyntaxError on line {exc.lineno}: {exc.msg}", True

    snippets: list[str] = []
    total_chars = 0
    for rel in ordered_py[:25]:
        content = read_repo_file(repo_dir, rel)
        chunk = f"=== {rel} ===\n{content[:12000]}"
        if total_chars + len(chunk) > 50000:
            break
        snippets.append(chunk)
        total_chars += len(chunk)

    api_key = _require_api_key()
    feedback_section = f"\n--- Retry Guidance ---\n{extra_feedback}\n" if extra_feedback else ""
    prompt = f"""You are an autonomous Python Bug Hunter & QA engineer.
No test suite was provided for this repository. Inspect the ENTIRE source code carefully from top to bottom to find real bugs (logic bugs, off-by-one `>` vs `>=`, inverted conditionals like `<` vs `>`, mutable default `=[]`, inverted/wrong math formulas, pagination offsets, case-sensitivity issues, missing validation/zero-division checks, or float precision errors).

Generate 3 to 5 thorough, clean pytest test cases that:
1. Include ALL needed imports in `imports_line` (`import pytest`, `import datetime`, etc.) AND import ONLY symbols that actually exist in the target module (strip `src/` prefix if under `src/`).
2. Choose simple, concrete inputs per test case (test 1 case or 1 boundary per assertion rather than combining multiple discounted items) and compute expected values explicitly (e.g., `10 * 100.0 * 0.90 == 900.0`) so you NEVER miscalculate arithmetic.
3. Directly trigger the real defects so buggy code FAILS clearly while a proper fix PASSES cleanly.
4. Never assert impossible or unrequested behavior, and never use blocked imports (`os`, `sys`, `subprocess`, `open`, `eval`, `exec`).
{feedback_section}
--- Repository Source Files ---
{chr(10).join(snippets)}
"""
    use_deep = bool(prefer_deep) if prefer_deep is not None else False
    hunt = _call_gemini_structured(api_key, prompt, BugHuntTests, prefer_deep=use_deep)
    chosen_target = (
        hunt.target_file if hunt.target_file in all_py else ordered_py[0]
    )
    target_stem = Path(chosen_target).stem
    test_rel = f"test_{target_stem}.py"
    if (repo_dir / test_rel).exists():
        test_rel = "test_bug_hunt.py"

    parts = [hunt.imports_line.strip(), ""]
    for idx, tc in enumerate(hunt.test_cases, start=1):
        safe_name = re.sub(r"[^a-zA-Z0-9_]", "_", tc.test_name.strip())
        if not safe_name.startswith("test_"):
            safe_name = f"test_{safe_name or idx}"
        dedented = textwrap.dedent(tc.test_body.strip("\n"))
        if not dedented.strip():
            continue
        indented_body = textwrap.indent(dedented, "    ")
        parts.append(f"def {safe_name}():\n{indented_body}\n")

    code_text = _inject_missing_test_imports("\n".join(parts))
    ast.parse(code_text)
    (repo_dir / test_rel).write_text(code_text.rstrip() + "\n", encoding="utf-8")

    bug_desc = "; ".join(hunt.suspected_bugs[:2]) if hunt.suspected_bugs else "Detected potential defect"
    return chosen_target, test_rel, bug_desc, False


def _is_local_repo_package(top_pkg: str, non_test_set: set[str]) -> bool:
    """Return True when top_pkg matches a local Python module or package anywhere in non_test_set."""
    return any(
        f == f"{top_pkg}.py"
        or f.startswith(f"{top_pkg}/")
        or f.endswith(f"/{top_pkg}.py")
        or f"/{top_pkg}/" in f
        for f in non_test_set
    )


def _classify_readonly_test_env_blockers(
    repo_dir: Path,
    ci_logs: str,
) -> tuple[list[str], list[str]]:
    """Identify protected test files whose collection failed solely on uninstalled 3rd-party imports."""
    norm = (ci_logs or "").replace("\\", "/")
    if not norm or "ModuleNotFoundError: No module named" not in norm:
        return [], []

    all_files = set(list_repo_files(repo_dir)) if not _is_project_root(repo_dir) else set()
    non_test_set = {f for f in all_files if not is_test_file(f)}

    header_re = re.compile(r"^_{4,}\s+ERROR\s+collecting\s+([^\s]+)\s+_{4,}$", re.MULTILINE)
    matches = list(header_re.finditer(norm))
    if not matches:
        return [], []

    blocked_tests: list[str] = []
    missing_pkgs: list[str] = []
    for idx, match in enumerate(matches):
        test_rel = match.group(1).strip().lstrip("./")
        start_pos = match.end()
        end_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(norm)
        blk = norm[start_pos:end_pos]
        if "ModuleNotFoundError: No module named" not in blk:
            continue
        frames = re.findall(r"^([^\s:]+\.py):\d+:", blk, flags=re.MULTILINE)
        src_frames = [f.lstrip("./") for f in frames if f.lstrip("./") in non_test_set]
        if src_frames:
            continue
        pkg_m = re.search(r"ModuleNotFoundError:\s*No module named ['\"]([^'\"]+)['\"]", blk)
        if not pkg_m:
            continue
        top_pkg = pkg_m.group(1).split(".", 1)[0]
        if _is_local_repo_package(top_pkg, non_test_set):
            continue
        if test_rel in all_files and test_rel not in blocked_tests:
            blocked_tests.append(test_rel)
        if top_pkg not in missing_pkgs:
            missing_pkgs.append(top_pkg)

    return blocked_tests, missing_pkgs


def _detect_external_env_blocker(
    repo_dir: Path,
    ci_logs: str,
    test_hashes: dict[str, str],
) -> str | None:
    """Detect missing external packages, pytest plugins, or VCS-generated _version files in triage."""
    text = (ci_logs or "").replace("\\", "/")
    if not text:
        return None

    plugin_m = re.search(r'ERROR:\s*Error importing plugin\s+"([^"]+)"', text)
    if plugin_m:
        return f"Missing pytest plugin '{plugin_m.group(1)}' in sandbox environment"

    cfg_m = re.search(r"ERROR:\s*Unknown config option:\s*([^\s\r\n]+)", text)
    if cfg_m:
        return f"Missing pytest plugin required by repo config option '{cfg_m.group(1)}'"

    arg_m = re.search(r"unrecognized arguments:\s*([^\r\n]+)", text)
    if arg_m and any(
        tok in arg_m.group(1)
        for tok in ("--asyncio-mode", "--cov", "--benchmark", "--timeout", "--ruff", "--flake8", "--mypy")
    ):
        return f"Missing pytest plugin required by repo addopts ({arg_m.group(1).strip()[:80]})"

    mod_matches = re.findall(r"No module named ['\"]([^'\"]+)['\"]", text)
    if not mod_matches:
        return None

    all_files = set(list_repo_files(repo_dir)) if not _is_project_root(repo_dir) else set()
    non_test_set = {f for f in all_files if not is_test_file(f)}
    has_manifest = any(
        (repo_dir / name).is_file()
        for name in ("pyproject.toml", "setup.cfg", "setup.py", "requirements.txt", "tox.ini")
    )
    multi_file_repo = has_manifest or len(test_hashes) >= 3 or len(non_test_set) >= 5

    for mod_name in mod_matches:
        if mod_name.endswith("._version") or mod_name == "_version":
            return f"Missing VCS build-generated version module '{mod_name}' (requires package build step)"
        top_pkg = mod_name.split(".", 1)[0]
        if top_pkg in sys.stdlib_module_names:
            continue
        if not _is_local_repo_package(top_pkg, non_test_set) and multi_file_repo:
            return f"Missing external dependency '{top_pkg}' not installed in zero-install sandbox"

    return None


def _collect_missing_external_modules(
    repo_dir: Path,
    ci_logs: str,
    test_hashes: dict[str, str],
) -> list[str]:
    """Identify uninstalled external modules/plugins cited in pytest failure output."""
    text = (ci_logs or "").replace("\\", "/")
    if not text:
        return []

    found: list[str] = []
    all_files = set(list_repo_files(repo_dir)) if not _is_project_root(repo_dir) else set()
    non_test_set = {f for f in all_files if not is_test_file(f)}

    plugin_m = re.search(r'ERROR:\s*Error importing plugin\s+"([^"]+)"', text)
    if plugin_m:
        found.append(plugin_m.group(1))
    if "Unknown config option: timeout" in text:
        found.append("pytest_timeout")
    if "Unknown config option: asyncio_mode" in text or "async def functions are not natively supported" in text:
        found.append("pytest_asyncio")
    if "fixture 'anyio_backend' not found" in text:
        found.append("anyio")

    _, test_missing = _classify_readonly_test_env_blockers(repo_dir, text)
    for mod in test_missing:
        if mod not in found:
            found.append(mod)

    has_manifest = any(
        (repo_dir / name).is_file()
        for name in ("pyproject.toml", "setup.cfg", "setup.py", "requirements.txt", "tox.ini")
    )
    multi_file_repo = has_manifest or len(test_hashes) >= 2 or len(non_test_set) >= 3
    if multi_file_repo:
        for mod_name in re.findall(r"No module named ['\"]([^'\"]+)['\"]", text):
            if mod_name.endswith("._version") or mod_name == "_version":
                continue
            top_pkg = mod_name.split(".", 1)[0]
            if top_pkg in sys.stdlib_module_names:
                continue
            if not _is_local_repo_package(top_pkg, non_test_set) and top_pkg not in found:
                found.append(top_pkg)
    return found


def _pin_target_from_traceback(
    ci_logs: str,
    candidate_targets: list[str],
) -> str | None:
    """Return a single unambiguous source file cited directly in pytest traceback frames."""
    norm = (ci_logs or "").replace("\\", "/")
    cand_set = set(candidate_targets)
    cited: list[str] = []
    for match in re.finditer(r"^([^\s:]+\.py):\d+:", norm, flags=re.MULTILINE):
        frame = match.group(1).lstrip("./")
        if frame in cand_set and frame not in cited:
            cited.append(frame)
    if len(cited) == 1:
        return cited[0]
    return None


def _select_fast_monorepo_targets(test_hashes: dict[str, str]) -> list[str]:
    """Select up to 8 fast unit-test targets first when a repo has >20 test files."""
    if len(test_hashes) <= 20:
        return []
    ranked = sorted(
        test_hashes.keys(),
        key=lambda p: (
            0 if ("unit_tests" in p.lower() or "/unit/" in p.lower()) else 1,
            0 if ("core" in p.lower() or p.count("/") <= 1) else 1,
            len(p),
            p,
        ),
    )
    return ranked[:8]


def triage_node(state: AgentState) -> dict[str, Any]:
    """Provision optional isolated repo env, run pytest (or Bug Hunter), and record SHA-256 test hashes."""
    start = time.perf_counter()
    started_at = float(state.get("started_at") or time.time())
    repo_dir = _repo_root(state)
    target_file = state.get("target_file") or ""
    test_file = state.get("test_file") or ""
    test_hashes = _capture_test_hashes(repo_dir, state)

    py_exe = state.get("python_executable") or ""
    env_cache_key = state.get("env_cache_key") or ""
    env_note = ""
    can_install_deps = bool(
        state.get("install_deps")
        and is_dep_install_allowed()
        and not _is_project_root(repo_dir)
    )
    if can_install_deps and not py_exe:
        env_info = provision_repo_environment(repo_dir)
        if env_info.get("python_executable"):
            py_exe = str(env_info["python_executable"])
            env_cache_key = str(env_info.get("env_cache_key") or "")
            env_note = f"{env_info.get('summary')} | "
            started_at = time.time()
        elif env_info.get("status") == "FAILED":
            env_note = f"{env_info.get('summary')} | "

    hunt_note = ""
    did_hunt = False
    is_syntax_fast = False
    if state.get("auto_hunt") or not test_hashes:
        record_rule_hit("AUTO_TEST_SYNTHESIZER")
        did_hunt = True
        target_file, test_file, bug_desc, is_syntax_fast = _auto_hunt_generate_tests(repo_dir, state)
        test_hashes = hash_test_files(repo_dir)
        hunt_note = f"Bug Hunter ({bug_desc}) -> generated {test_file} | "

    if test_file:
        targets: list[str] | None = [test_file]
    else:
        mono_targets = _select_fast_monorepo_targets(test_hashes)
        targets = mono_targets or None
        if mono_targets:
            record_rule_hit("FAST_SUITE_SCOPING")
            env_note += f"Fast suite scope ({len(mono_targets)}/{len(test_hashes)} tests) | "
    passed, output = _run_pytest(
        repo_dir,
        test_targets=targets,
        maxfail=5,
        python_executable=py_exe or None,
    )

    if not passed and "Pytest execution timed out" in output and not test_file and len(test_hashes) > 4:
        fast_smoke = sorted(test_hashes.keys(), key=lambda p: (len(p), p))[:4]
        record_rule_hit("FAST_SUITE_SCOPING")
        env_note += f"Timeout smoke scope ({len(fast_smoke)}/{len(test_hashes)} tests) | "
        targets = fast_smoke
        passed, output = _run_pytest(
            repo_dir,
            test_targets=fast_smoke,
            maxfail=5,
            python_executable=py_exe or None,
        )

    if not passed and (
        "no tests ran" in output.lower() or "collected 0 items" in output.lower()
    ):
        record_rule_hit("AUTO_TEST_SYNTHESIZER")
        did_hunt = True
        target_file, test_file, bug_desc, is_syntax_fast = _auto_hunt_generate_tests(
            repo_dir, state
        )
        test_hashes = hash_test_files(repo_dir)
        hunt_note = f"Auto-Test Synthesizer ({bug_desc}) -> generated {test_file} | "
        targets = [test_file] if test_file else None
        passed, output = _run_pytest(
            repo_dir,
            test_targets=targets,
            maxfail=5,
            python_executable=py_exe or None,
        )

    if not passed and can_install_deps:
        missing_mods = _collect_missing_external_modules(repo_dir, output, test_hashes)
        missing_pkgs = resolve_packages_for_modules(missing_mods)
        if missing_pkgs:
            if py_exe:
                ok_dyn, inst_dyn = install_packages_into_env(py_exe, missing_pkgs)
                if ok_dyn and inst_dyn:
                    env_note += f"Installed missing {', '.join(inst_dyn[:4])} | "
            else:
                dyn_info = provision_repo_environment(repo_dir, extra_packages=missing_pkgs)
                if dyn_info.get("python_executable"):
                    py_exe = str(dyn_info["python_executable"])
                    env_cache_key = str(dyn_info.get("env_cache_key") or "")
                    env_note += f"{dyn_info.get('summary')} | "
            if py_exe:
                started_at = time.time()
                passed, output = _run_pytest(
                    repo_dir,
                    test_targets=targets,
                    maxfail=5,
                    python_executable=py_exe,
                )

    # Self-verify Bug Hunter output: retry once if generated tests crashed on NameError/ImportError
    # or passed trivially without exposing real defects on substantial files.
    if did_hunt and not is_syntax_fast:
        retry_reason = ""
        if not passed and _is_generated_test_broken(output, test_file):
            retry_reason = f"Your previous generated test file failed with its own import/name error:\n{output[-1500:]}"
        elif passed and target_file and len(read_repo_file(repo_dir, target_file)) > 800:
            retry_reason = (
                "All generated tests passed on the unpatched file without triggering the bugs. "
                "Write concrete assertions targeting the actual buggy conditions (mutable defaults, inverted dates/thresholds, math/discount/currency formulas, pagination, zero division)."
            )

        if retry_reason:
            (repo_dir / test_file).unlink(missing_ok=True)
            target_file, test_file, bug_desc, _ = _auto_hunt_generate_tests(
                repo_dir,
                state,
                extra_feedback=retry_reason,
                prefer_deep=True,
            )
            test_hashes = hash_test_files(repo_dir)
            hunt_note = f"Bug Hunter ({bug_desc}) -> generated {test_file} | "
            passed, output = _run_pytest(
                repo_dir,
                test_targets=[test_file],
                maxfail=5,
                python_executable=py_exe or None,
            )

    # If some (or all) test files fail solely due to uninstalled external imports directly
    # inside protected test files, re-run only runnable tests (or fail fast if none remain).
    ignored_test_files: list[str] = []
    env_missing: list[str] = []
    for _ in range(4):
        if passed:
            break
        blocked_tests, missing_pkgs = _classify_readonly_test_env_blockers(repo_dir, output)
        new_blocked = [t for t in blocked_tests if t not in ignored_test_files]
        if not new_blocked:
            break
        ignored_test_files.extend(new_blocked)
        for pkg in missing_pkgs:
            if pkg not in env_missing:
                env_missing.append(pkg)
        ignored_set = set(ignored_test_files)
        runnable_tests = [t for t in sorted(test_hashes) if t not in ignored_set]
        if not runnable_tests:
            pkgs = ", ".join(env_missing)
            report = _extract_triage_report(target_file or "unknown", False, output)
            summary = (
                f"{env_note}Blocked by missing test environment dependency ({pkgs}) imported directly inside protected test files; "
                f"{len(test_hashes)} test file(s) hashed"
            )
            output = (
                f"{output}\n\n"
                f"[AegisCI Environment Guard] Protected read-only test files directly import uninstalled package(s): {pkgs}. "
                "No source patch can install external packages cleanly in the sandbox."
            )
            return {
                "repo_dir": str(repo_dir),
                "started_at": started_at,
                "python_executable": py_exe,
                "env_cache_key": env_cache_key,
                "target_file": target_file,
                "test_file": test_file,
                "test_hashes": test_hashes,
                "ignored_test_files": ignored_test_files,
                "ci_logs": output,
                "triage_report": report.model_dump(),
                "test_status": "UNFIXABLE_ENV",
                "escalation_reason": summary,
                "escalation_tail": "\n".join(output.splitlines()[-30:]),
                "trace_events": [_make_trace("triage", "UNFIXABLE_ENV", start, summary)],
            }
        passed, runnable_output = _run_pytest(
            repo_dir,
            test_targets=runnable_tests,
            maxfail=5,
            python_executable=py_exe or None,
        )
        skip_banner = (
            f"[AegisCI Environment Guard] Skipped {len(ignored_test_files)} test file(s) "
            f"requiring uninstalled sandbox packages ({', '.join(env_missing)}): "
            f"{', '.join(ignored_test_files)}"
        )
        output = f"{skip_banner}\n\n{runnable_output}"
        test_file = ""

    if not passed:
        ext_blocker = _detect_external_env_blocker(repo_dir, output, test_hashes)
        if ext_blocker:
            report = _extract_triage_report(target_file or "unknown", False, output)
            summary = f"{env_note}Environment Guard: {ext_blocker} | {len(test_hashes)} test file(s) hashed"
            output = (
                f"{output}\n\n"
                f"[AegisCI Environment Guard] {ext_blocker}. "
                "Cannot execute full test suite cleanly without resolving missing third-party dependencies."
            )
            return {
                "repo_dir": str(repo_dir),
                "started_at": started_at,
                "python_executable": py_exe,
                "env_cache_key": env_cache_key,
                "target_file": target_file,
                "test_file": test_file,
                "test_hashes": test_hashes,
                "ignored_test_files": ignored_test_files,
                "ci_logs": output,
                "triage_report": report.model_dump(),
                "test_status": "UNFIXABLE_ENV",
                "escalation_reason": summary,
                "escalation_tail": "\n".join(output.splitlines()[-30:]),
                "trace_events": [_make_trace("triage", "UNFIXABLE_ENV", start, summary)],
            }

    # Ensure test_file tracks the actual failing test file in multi-file suites.
    if not passed and not test_file:
        failing_files = _extract_failing_test_files(output, set(test_hashes.keys()))
        if failing_files:
            test_file = failing_files[0]
            if len(failing_files) > 1 and not ignored_test_files:
                _, focused_out = _run_pytest(
                    repo_dir,
                    test_targets=[test_file],
                    maxfail=5,
                    python_executable=py_exe or None,
                )
                if focused_out:
                    output = focused_out

    suspected = target_file or "unknown"
    report = _extract_triage_report(suspected, passed, output)
    status = "PASSED" if passed else "FAILED"
    mod_tag = ""
    if not passed and report.error_type == "ModuleNotFoundError":
        mod_m = re.search(r"No module named ['\"]([^'\"]+)['\"]", output)
        if mod_m:
            mod_tag = f" ('{mod_m.group(1)}' not installed in sandbox)"
    skip_note = (
        f" (skipped {len(ignored_test_files)} env-blocked: {', '.join(env_missing)})"
        if ignored_test_files
        else ""
    )
    summary = (
        f"{env_note}{hunt_note}All runnable tests pass{skip_note}"
        if passed
        else f"{env_note}{hunt_note}{len(report.failing_tests) or 1} failure(s): {report.error_type}{mod_tag}{skip_note} | {len(test_hashes)} test file(s) hashed"
    )
    return {
        "repo_dir": str(repo_dir),
        "started_at": started_at,
        "python_executable": py_exe,
        "env_cache_key": env_cache_key,
        "target_file": target_file,
        "test_file": test_file,
        "test_hashes": test_hashes,
        "ignored_test_files": ignored_test_files,
        "ci_logs": output,
        "triage_report": report.model_dump(),
        "test_status": status,
        "trace_events": [_make_trace("triage", status, start, summary)],
    }


def _extract_ast_symbols(source: str) -> dict[str, Any]:
    """Extract classes, functions/methods, imports, and globals from Python source."""
    symbols: dict[str, Any] = {
        "classes": [],
        "functions": [],
        "imports": [],
        "globals": [],
    }
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        symbols["parse_error"] = f"Line {exc.lineno}: {exc.msg}"
        symbols["classes"] = re.findall(r"^\s*class\s+([A-Za-z_][A-Za-z0-9_]*)", source, re.MULTILINE)[:25]
        symbols["functions"] = re.findall(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)", source, re.MULTILINE)[:40]
        return symbols

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                symbols["imports"].append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                symbols["imports"].append(f"{mod}.{alias.name}" if mod else alias.name)
        elif isinstance(node, ast.ClassDef):
            symbols["classes"].append(node.name)
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbols["functions"].append(f"{node.name}.{item.name}")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols["functions"].append(node.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    symbols["globals"].append(tgt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            symbols["globals"].append(node.target.id)

    for key in ("classes", "functions", "imports", "globals"):
        symbols[key] = symbols[key][:40]
    return symbols


def researcher_node(state: AgentState) -> dict[str, Any]:
    """Hunt across repo_dir and produce a structured Deep Research dossier saved under research_id."""
    start = time.perf_counter()
    api_key = _require_api_key()
    repo_dir = _repo_root(state)
    all_set = set(list_repo_files(repo_dir)) if not _is_project_root(repo_dir) else set()
    failing_from_log = (
        _extract_failing_test_file(state.get("ci_logs", ""), all_set)
        if all_set
        else None
    )
    raw_test = (
        state.get("test_file")
        or failing_from_log
        or next(iter(state.get("test_hashes") or {}), "")
    )
    test_rel = Path(raw_test).as_posix() if raw_test else ""

    triage_report = dict(state.get("triage_report") or {})
    user_id = state.get("user_id") or ""
    debug_id = state.get("debug_id") or ""
    error_type = triage_report.get("error_type", "TestFailure")
    dossier: DeepResearchDossier | None = None
    recalled_patterns: list[dict[str, Any]] = []

    if _is_project_root(repo_dir) and state.get("target_file"):
        target_rel = Path(state["target_file"]).as_posix()
        inspected_files = [test_rel, target_rel]
        target_text = read_repo_file(repo_dir, target_rel)
        test_text = read_repo_file(repo_dir, test_rel)
        context_files: dict[str, str] = {}
    else:
        inspected_files, non_test_files = _hunt_relevant_files(
            repo_dir, test_rel, state.get("ci_logs", "")
        )
        test_text = (
            read_repo_file(repo_dir, test_rel)
            if test_rel in inspected_files
            else ""
        )
        staged = state.get("staged_patches") or {}
        file_map = {
            rel: staged.get(rel) or read_repo_file(repo_dir, rel)
            for rel in inspected_files
        }

        explicit_target = state.get("target_file") or ""
        if explicit_target and explicit_target in non_test_files and len(non_test_files) == 1:
            target_rel = explicit_target
        elif len(non_test_files) == 1:
            target_rel = non_test_files[0]
        else:
            ci_logs_full = state.get("ci_logs", "")
            ci_logs_text = ci_logs_full[-3500:]
            non_init = [f for f in non_test_files if f.rsplit("/", 1)[-1] != "__init__.py"]
            non_empty_init = [
                f for f in non_test_files
                if f.rsplit("/", 1)[-1] == "__init__.py" and file_map.get(f, "").strip()
            ]
            ordered_candidates = (non_init + non_empty_init) or non_test_files
            cited_src = [
                f for f in ordered_candidates
                if f in ci_logs_full or f.rsplit("/", 1)[-1] in ci_logs_full
            ]
            prioritized_candidates = []
            for rel in cited_src + ordered_candidates:
                if rel not in prioritized_candidates:
                    prioritized_candidates.append(rel)
            candidate_targets = prioritized_candidates[:25]

            # Fast 0-ms deterministic pin when pytest traceback blames 1 unambiguous source file
            pinned = _pin_target_from_traceback(ci_logs_full, prioritized_candidates)
            if pinned:
                target_rel = pinned
            else:
                # Single-call combined TargetSelection + DeepResearchDossier for multi-file repos
                test_top = [f for f in inspected_files if is_test_file(f)][:3]
                top_files = []
                for rel in test_top + cited_src + candidate_targets + inspected_files:
                    if rel not in top_files:
                        top_files.append(rel)
                    if len(top_files) >= 10:
                        break

                files_blob = "\n\n".join(
                    f"=== {rel} ===\n{file_map[rel][:2500]}" for rel in top_files
                )
                query_text = (
                    f"{test_rel} {triage_report.get('error_summary', '')} {ci_logs_full[:2000]}"
                )
                user_patterns = (
                    recall_user_fixes(
                        user_id, error_type=error_type, query_text=query_text, limit=3
                    )
                    if is_valid_user_id(user_id)
                    else []
                )
                global_patterns = recall_similar_fixes(
                    error_type=error_type, query_text=query_text, limit=3
                )
                fts_patterns = search_learned_patterns(query_text, limit=3)
                recalled_patterns = (
                    user_patterns
                    + fts_patterns
                    + [{**item, "source": "global_memory"} for item in global_patterns]
                )
                recalled_blob = "\n".join(
                    f"- ({p.get('source', 'memory')}) {p.get('error_type')}: {p.get('root_cause')} -> {p.get('fix_pattern')}"
                    for p in recalled_patterns[:6]
                ) or "None"

                combined_prompt = f"""You are the Deep Research architect in a CI/CD failure-healing system.
In a single pass, identify the ONE root-cause source file causing the pytest failure AND produce a structured Deep Research dossier.

CRITICAL RULES:
- `target_file` MUST be copied verbatim as one exact string from: {candidate_targets}
- Trace the failure to the module implementing the buggy behavior itself (do NOT pick an upstream wrapper/API facade that merely delegates, and do NOT pick an unrelated module whose own tests pass).

--- Pytest Failure ---
{ci_logs_text}

--- Repository Files ---
{files_blob}

--- Recalled User & Global Fix Patterns ---
{recalled_blob}
"""
                combined = _call_gemini_structured(
                    api_key, combined_prompt, CombinedResearchDossier
                )
                target_rel = _resolve_target_selection(
                    combined.target_file,
                    non_test_files,
                    explicit_target=explicit_target,
                )
                dossier = combined

        target_text = file_map.get(target_rel) or read_repo_file(repo_dir, target_rel)
        subsuite_tests = _matching_subsuite_tests(repo_dir, target_rel)
        if subsuite_tests and test_rel not in subsuite_tests:
            test_rel = subsuite_tests[0]
            test_text = read_repo_file(repo_dir, test_rel)
        # Keep only up to 4 directly related files (imports/cited neighbors) so downstream prompts stay fast.
        related_priority: list[str] = []
        for imp in _discover_imports(target_text, set(non_test_files)) + _discover_imports(test_text, set(non_test_files)):
            if imp != target_rel and imp not in related_priority:
                related_priority.append(imp)
        for rel in inspected_files:
            if rel != target_rel and not is_test_file(rel) and rel not in related_priority:
                related_priority.append(rel)
        context_files = {
            rel: file_map[rel][:2500]
            for rel in related_priority[:4]
            if rel in file_map
        }

    triage_report["suspected_file"] = target_rel
    ast_symbols = _extract_ast_symbols(target_text)

    if dossier is None:
        query_text = f"{target_rel} {triage_report.get('error_summary', '')} {state.get('ci_logs', '')[:2000]}"

        user_patterns = (
            recall_user_fixes(user_id, error_type=error_type, query_text=query_text, limit=3)
            if is_valid_user_id(user_id)
            else []
        )
        global_patterns = recall_similar_fixes(
            error_type=error_type, query_text=query_text, limit=3
        )
        fts_patterns = search_learned_patterns(query_text, limit=3)
        recalled_patterns = (
            user_patterns
            + fts_patterns
            + [{**item, "source": "global_memory"} for item in global_patterns]
        )

        recalled_blob = "\n".join(
            f"- ({p.get('source', 'memory')}) {p.get('error_type')}: {p.get('root_cause')} -> {p.get('fix_pattern')}"
            for p in recalled_patterns[:6]
        ) or "None"

        research_prompt = f"""You are the Deep Research architect in a CI/CD failure-healing system.
Analyze the failing pytest logs, target module AST symbols, source code, and recalled historical fix patterns to create a concise structured Deep Research dossier.

--- Target File: {target_rel} ---
AST Symbols: {ast_symbols}
{target_text[:20000]}

--- Failing Tests: {test_rel} ---
{test_text[:3000]}

--- Pytest Failure Logs ---
{state.get('ci_logs', '')[-3500:]}

--- Recalled User & Global Fix Patterns ---
{recalled_blob}
"""
        dossier = _call_gemini_structured(api_key, research_prompt, DeepResearchDossier)

    if is_valid_user_id(user_id) and debug_id:
        research_id = save_deep_research(
            user_id,
            debug_id=debug_id,
            failure_category=dossier.failure_category,
            root_cause_summary=dossier.root_cause_summary,
            ast_symbols=ast_symbols,
            recalled_patterns=recalled_patterns[:6],
            edge_case_risks=dossier.edge_case_risks,
            recommended_strategy=dossier.recommended_strategy,
        )
    else:
        research_id = generate_research_id()

    research_report = {
        "research_id": research_id,
        "debug_id": debug_id,
        "failure_category": dossier.failure_category,
        "root_cause_summary": dossier.root_cause_summary,
        "ast_symbols": ast_symbols,
        "recalled_patterns": recalled_patterns[:6],
        "edge_case_risks": dossier.edge_case_risks,
        "recommended_strategy": dossier.recommended_strategy,
    }

    chain = " -> ".join(inspected_files[:5])
    summary = (
        f"Deep Research {research_id} ({dossier.failure_category}) | "
        f"Hunted {len(inspected_files)} files ({chain}); target: {target_rel}"
    )
    return {
        "target_file": target_rel,
        "test_file": test_rel,
        "research_id": research_id,
        "research_report": research_report,
        "inspected_files": inspected_files,
        "context_files": context_files,
        "file_contents": target_text,
        "test_contents": test_text,
        "triage_report": triage_report,
        "memory_hits": recalled_patterns[:6],
        "trace_events": [_make_trace("researcher", "OK", start, summary)],
    }


def patcher_node(state: AgentState) -> dict[str, Any]:
    """Recall episodic memory and propose a structured FixProposal via Gemini."""
    start = time.perf_counter()
    api_key = _require_api_key()

    triage = state.get("triage_report") or {}
    error_type = triage.get("error_type", "TestFailure")
    query_text = f"{state['target_file']} {triage.get('error_summary', '')} {state.get('ci_logs', '')}"
    existing_hits = list(state.get("memory_hits") or [])
    if existing_hits:
        memory_hits = existing_hits
    else:
        fts_hits = search_learned_patterns(query_text, limit=3)
        sim_hits = recall_similar_fixes(error_type=error_type, query_text=query_text, limit=3)
        memory_hits = (fts_hits + sim_hits)[:6]

    if error_type in ("SyntaxError", "IndentationError"):
        record_rule_hit("SYNTAX_SURGICAL_REPAIR")
    elif error_type == "ModuleNotFoundError":
        record_rule_hit("DEPENDENCY_FALLBACK_SHIM")

    anti_hits = search_anti_patterns(query_text, limit=2)
    anti_section = ""
    if anti_hits:
        anti_lines = [
            f"- Avoid: {a.get('failed_approach', '')} (previously failed: {a.get('failure_reason', '')[:160]})"
            for a in anti_hits
        ]
        anti_section = "\n--- Anti-Patterns to Avoid (previous failed strategies) ---\n" + "\n".join(anti_lines) + "\n"

    memory_section = ""
    if memory_hits:
        mem_lines = [
            f"- [{hit.get('error_type', error_type)}] {hit.get('target_file', state['target_file'])}: {hit.get('root_cause', '')} -> {hit.get('fix_pattern', '')}"
            for hit in memory_hits
        ]
        memory_section = (
            "\n--- Episodic Fix Memory (user & global past approved lessons) ---\n"
            + "\n".join(mem_lines)
            + "\n"
        )
    memory_section += anti_section

    research_section = ""
    research_report = state.get("research_report")
    if research_report:
        research_section = (
            f"\n--- Deep Research Dossier ({research_report.get('research_id', state.get('research_id', ''))}) ---\n"
            f"Failure Category: {research_report.get('failure_category', '')}\n"
            f"Root Cause: {research_report.get('root_cause_summary', '')}\n"
            f"AST Symbols: {research_report.get('ast_symbols', {})}\n"
            f"Edge-Case Risks: {research_report.get('edge_case_risks', [])}\n"
            f"Recommended Strategy: {research_report.get('recommended_strategy', '')}\n"
        )

    context_section = ""
    if state.get("context_files"):
        ctx_blocks = [
            f"--- Related File: {rel} ---\n{content[:2000]}"
            for rel, content in list(state["context_files"].items())[:4]
            if rel != state["test_file"]
        ]
        if ctx_blocks:
            context_section = "\n" + "\n\n".join(ctx_blocks) + "\n"

    history_section = ""
    if state.get("patch_history"):
        blocks = []
        orig_lines = state["file_contents"].splitlines(keepends=True)
        for idx, item in enumerate(state["patch_history"], start=1):
            attempt_diff = "".join(
                difflib.unified_diff(
                    orig_lines,
                    (item.get("fixed_code") or "").splitlines(keepends=True),
                    fromfile="a/orig",
                    tofile=f"b/attempt_{idx}",
                )
            )[:1800]
            blocks.append(
                f"Attempt {idx} ({item.get('source', 'verifier')}) explanation: {item['explanation']}\n"
                f"Attempt {idx} diff:\n{attempt_diff or '(no diff)'}\n"
                f"Attempt {idx} error:\n{(item.get('error') or '')[-1500:]}"
            )
        history_section = (
            "\n--- Previous Failed Attempts (do not repeat) ---\n"
            + "\n\n".join(blocks)
            + "\n"
        )

    prompt = f"""You are an autonomous Python debugging agent.
Fix the root bug in {state['target_file']} so all tests in {state['test_file']} (and any edge-case checks matching the documented spec) pass.
Do NOT monkeypatch, overwrite, or rebind attributes or methods on external modules/classes outside {state['target_file']}; implement clean, idiomatic fixes directly in {state['target_file']}.
If the error is `ModuleNotFoundError` for a third-party package unavailable in the sandbox, add a clean `try/except ImportError` fallback (preserving existing interfaces and signatures) or fix a broken local import path.
Audit the ENTIRE file from top to bottom: fix BOTH the failing test assertions AND any adjacent bugs in neighboring classes/methods (mutable default arguments, boundary inequalities, discount/tax/currency formulas, pagination offsets, division by zero, or syntax errors).
Ensure `fixed_code` is the COMPLETE, syntactically valid source of {state['target_file']} from top to bottom without truncating any strings or functions.
Return valid JSON matching the schema:
- explanation: concise 2-line explanation of the root cause and fix
- fixed_code: complete valid Python source for {state['target_file']} with no markdown fences

--- Triage Report ---
{triage}

--- Target File: {state['target_file']} ---
{state['file_contents'][:80000]}

--- Test File: {state['test_file']} ---
{state['test_contents'][:4000]}
{context_section}
--- Latest pytest output ---
{state['ci_logs'][-4000:]}
{research_section}{memory_section}{history_section}"""

    proposal = _call_gemini_structured(
        api_key,
        prompt,
        FixProposal,
        prefer_deep=(state.get("retry_count", 0) >= 2),
    )
    attempt_num = state.get("retry_count", 0) + 1
    mem_tag = f" | Memory Hit ({len(memory_hits)})" if memory_hits else ""
    summary = f"Proposed patch for {state['target_file']} (attempt {attempt_num}/3){mem_tag}"
    return {
        "current_patch": proposal.model_dump(),
        "memory_hits": memory_hits,
        "trace_events": [_make_trace("patcher", "OK", start, summary)],
    }


def _scoped_test_targets(
    repo_dir: Path,
    check_root: Path,
    state: AgentState,
    extra_test: str | None = None,
) -> list[str] | None:
    """Resolve the exact pytest target list consistently across verifier, critic, and finalize."""
    if _is_project_root(repo_dir):
        targets = [state["test_file"]]
        if extra_test and extra_test not in targets:
            targets.append(extra_test)
        return targets
    subsuite_tests = _matching_subsuite_tests(check_root, state.get("target_file") or "")
    if subsuite_tests:
        targets = list(subsuite_tests)
        if extra_test and extra_test not in targets:
            targets.append(extra_test)
        return targets
    ignored = set(state.get("ignored_test_files") or [])
    if ignored:
        runnable = [t for t in sorted((state.get("test_hashes") or {}).keys()) if t not in ignored]
        if runnable:
            if extra_test and extra_test not in runnable:
                runnable.append(extra_test)
            return runnable
    return None


def verifier_node(state: AgentState) -> dict[str, Any]:
    """Apply staged + candidate patch in an isolated temp sandbox, run pytest, and compute unified diff."""
    start = time.perf_counter()
    repo_dir = _repo_root(state)
    patch = state["current_patch"] or {}
    target_file = state["target_file"]
    fixed_code = patch.get("fixed_code", "").rstrip() + "\n"
    original_code = state["file_contents"]

    staged_patches = dict(state.get("staged_patches") or {})
    candidate_patches = {**staged_patches, target_file: fixed_code}
    staged_explanations = list(state.get("staged_explanations") or [])
    new_expl = (patch.get("explanation") or "").strip()
    expl_entry = f"{target_file}: {new_expl}" if new_expl else target_file
    updated_explanations = [*staged_explanations, expl_entry]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        _copy_staged_patches(repo_dir, tmp_path, state, extra_patches={target_file: fixed_code})

        targets = _scoped_test_targets(repo_dir, tmp_path, state)
        primary_test = Path(state["test_file"]).as_posix() if state.get("test_file") else ""
        ignored_set = set(state.get("ignored_test_files") or [])
        total_repo_tests = len(state.get("test_hashes") or {})
        use_fast_fail = bool(
            primary_test
            and primary_test not in ignored_set
            and (
                (targets is None and total_repo_tests > 1)
                or (isinstance(targets, list) and len(targets) > 1 and primary_test in targets)
            )
        )
        py_exe = state.get("python_executable") or None
        primary_passed = False
        next_test_cand = ""
        focused_next_output = ""
        if use_fast_fail:
            primary_passed, output = _run_pytest(
                tmp_path,
                test_targets=[primary_test],
                maxfail=5,
                python_executable=py_exe,
            )
            if primary_passed:
                passed, output = _run_pytest(
                    tmp_path,
                    test_targets=targets,
                    maxfail=5,
                    python_executable=py_exe,
                )
                if not passed and len(candidate_patches) < 15:
                    test_hash_keys = set((state.get("test_hashes") or {}).keys())
                    rem_failing = _extract_failing_test_files(output, test_hash_keys)
                    solved_set = set(state.get("solved_test_files") or [])
                    if (
                        rem_failing
                        and primary_test not in rem_failing
                        and not (solved_set & set(rem_failing))
                    ):
                        next_test_cand = rem_failing[0]
                        _, focused_next_output = _run_pytest(
                            tmp_path,
                            test_targets=[next_test_cand],
                            maxfail=5,
                            python_executable=py_exe,
                        )
            else:
                passed = False
        else:
            passed, output = _run_pytest(
                tmp_path,
                test_targets=targets,
                maxfail=5,
                python_executable=py_exe,
            )
            primary_passed = passed

    diff_text = _build_combined_diff(
        repo_dir,
        candidate_patches,
        fallback_target=target_file,
        fallback_orig=original_code,
    )

    if passed:
        if len(candidate_patches) > 1:
            record_rule_hit("MULTI_FILE_BLAST_GUARD")
        merged_expl = (
            "\n".join(f"- {item}" for item in updated_explanations)
            if len(candidate_patches) > 1
            else new_expl
        )
        return {
            "staged_patches": candidate_patches,
            "staged_explanations": updated_explanations,
            "current_patch": {**patch, "explanation": merged_expl},
            "diff_text": diff_text,
            "ci_logs": output,
            "test_status": "PASSED",
            "trace_events": [
                _make_trace(
                    "verifier",
                    "PASSED",
                    start,
                    f"Sandbox pytest passed ({len(candidate_patches)} file{'s' if len(candidate_patches) != 1 else ''} patched)"
                    if len(candidate_patches) > 1
                    else "Sandbox pytest passed",
                )
            ],
        }

    # Multi-file healing: if the current target's tests turned green with zero regressions on solved tests,
    # promote this patch cleanly and advance to the next remaining failing test file.
    if next_test_cand and (time.time() - float(state.get("started_at") or time.time())) < 78.0:
        solved_set = set(state.get("solved_test_files") or [])
        next_logs = focused_next_output or output
        next_triage = _extract_triage_report("", False, next_logs).model_dump()
        return {
            "staged_patches": candidate_patches,
            "staged_explanations": updated_explanations,
            "solved_test_files": sorted(solved_set | {primary_test}),
            "diff_text": diff_text,
            "ci_logs": next_logs,
            "triage_report": next_triage,
            "target_file": "",
            "test_file": next_test_cand,
            "retry_count": 0,
            "patch_history": [],
            "memory_hits": [],
            "test_status": "NEXT_TARGET",
            "trace_events": [
                _make_trace(
                    "verifier",
                    "OK",
                    start,
                    f"Fixed {target_file} ({primary_test} green); advancing to {next_test_cand} ({len(candidate_patches)} staged)",
                )
            ],
        }

    new_retry_count = state.get("retry_count", 0) + 1
    record_anti_pattern(
        error_signature=(state.get("triage_report") or {}).get("error_type", "TestFailure"),
        target_file=target_file,
        failed_approach=patch.get("explanation", ""),
        failure_reason=output[-350:],
    )
    updated_history = list(state.get("patch_history", []))
    updated_history.append(
        {
            "attempt": new_retry_count,
            "source": "verifier",
            "explanation": patch.get("explanation", ""),
            "fixed_code": fixed_code,
            "error": output,
        }
    )
    return {
        "diff_text": diff_text,
        "ci_logs": output,
        "test_status": "FAILED",
        "retry_count": new_retry_count,
        "patch_history": updated_history,
        "trace_events": [
            _make_trace(
                "verifier",
                "FAILED",
                start,
                f"Sandbox pytest failed (retry {new_retry_count}/3)",
            )
        ],
    }


def _count_diff_lines(diff_text: str) -> int:
    count = 0
    for line in diff_text.splitlines():
        if line.startswith(("+++", "---", "@@")):
            continue
        if line.startswith(("+", "-")):
            count += 1
    return count


def _count_pytest_outcomes(output: str) -> tuple[int, int]:
    """Sum verified pytest passed and failed/error counts across pytest summary lines."""
    passed = sum(int(n) for n in re.findall(r"\b(\d+)\s+passed\b", output or ""))
    failed = sum(
        int(n) for n in re.findall(r"\b(\d+)\s+(?:failed|error|errors)\b", output or "")
    )
    return passed, failed


def _count_ast_test_functions(code_text: str) -> int:
    """Count top-level or class-level pytest test_* functions parsed cleanly by ast."""
    try:
        tree = ast.parse(code_text)
    except SyntaxError:
        return 0
    count = 0
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
            "test_"
        ):
            count += 1
    return count


def _compute_genuine_confidence(
    *,
    test_integrity_verified: bool,
    ast_valid: bool,
    ground_truth_tests: bool,
    existing_tests_passed: bool,
    existing_passed_count: int,
    adversarial_executed: bool,
    adversarial_passed: bool,
    adversarial_verified_count: int,
    lines_changed: int,
    retry_count: int,
    full_repo_scope: bool,
) -> tuple[int, dict[str, Any], str]:
    """Compute a genuine 0-100 score strictly from measured verification signals."""
    integrity_pts = 0
    if test_integrity_verified:
        integrity_pts += 15
    if ast_valid:
        integrity_pts += 5
    if existing_tests_passed:
        integrity_pts += 10 if ground_truth_tests else 4

    coverage_pts = 0
    if existing_tests_passed and existing_passed_count > 0:
        coverage_pts = min(25, 10 + existing_passed_count * 3)
        if not full_repo_scope:
            coverage_pts = max(5, coverage_pts - 10)

    adversarial_pts = 0
    if adversarial_executed and adversarial_passed and adversarial_verified_count > 0:
        adversarial_pts = min(25, 10 + adversarial_verified_count * 5)

    if lines_changed <= 0:
        blast_pts = 8
    elif lines_changed <= 6:
        blast_pts = 12
    elif lines_changed <= 18:
        blast_pts = 9
    elif lines_changed <= 45:
        blast_pts = 6
    else:
        blast_pts = 3

    retry_pts = 8 if retry_count == 0 else (4 if retry_count == 1 else 1)
    precision_pts = blast_pts + retry_pts

    score = max(0, min(100, integrity_pts + coverage_pts + adversarial_pts + precision_pts))
    breakdown = {
        "integrity_and_ground_truth": integrity_pts,
        "suite_execution_coverage": coverage_pts,
        "adversarial_edge_verification": adversarial_pts,
        "diff_precision_and_convergence": precision_pts,
        "existing_tests_passed_count": existing_passed_count,
        "adversarial_tests_passed_count": adversarial_verified_count,
        "ground_truth_tests": ground_truth_tests,
        "full_repo_scope": full_repo_scope,
        "retries_used": retry_count,
    }
    scope_note = "full repo suite" if full_repo_scope else "target sub-suite only"
    ground_note = "pre-existing tests" if ground_truth_tests else "auto-generated tests"
    adv_note = (
        f"{adversarial_verified_count} adversarial stress tests passed"
        if (adversarial_executed and adversarial_passed and adversarial_verified_count > 0)
        else "adversarial tests skipped/not executed"
    )
    summary = (
        f"{existing_passed_count} repo tests ({ground_note}, {scope_note}) | "
        f"{adv_note} | {lines_changed} lines changed | {retry_count} retries | "
        f"Rubric: {integrity_pts}/30 + {coverage_pts}/25 + {adversarial_pts}/25 + {precision_pts}/20"
    )
    return score, breakdown, summary


def critic_node(state: AgentState) -> dict[str, Any]:
    """Adversarial Critic: SHA-256 test guard, AST validation, and edge-case stress testing."""
    start = time.perf_counter()
    repo_dir = _repo_root(state)
    patch = state.get("current_patch") or {}
    fixed_code = patch.get("fixed_code", "").rstrip() + "\n"
    staged_patches = dict(state.get("staged_patches") or {})
    if state.get("target_file") and state["target_file"] not in staged_patches and patch.get("fixed_code"):
        staged_patches[state["target_file"]] = fixed_code
    lines_changed = _count_diff_lines(state.get("diff_text", ""))
    retry_count = int(state.get("retry_count", 0) or 0)
    existing_passed_count, _ = _count_pytest_outcomes(state.get("ci_logs", ""))
    ground_truth_tests = not bool(state.get("auto_hunt", False))

    # 1. Deterministic AST syntax validation across all staged patched files
    try:
        for patched_src in staged_patches.values() or [fixed_code]:
            ast.parse(patched_src)
    except SyntaxError as exc:
        new_retry = state.get("retry_count", 0) + 1
        updated_history = list(state.get("patch_history", []))
        updated_history.append(
            {
                "attempt": new_retry,
                "source": "critic_ast",
                "explanation": patch.get("explanation", ""),
                "fixed_code": fixed_code,
                "error": f"SyntaxError: {exc}",
            }
        )
        return {
            "test_status": "FAILED",
            "retry_count": new_retry,
            "patch_history": updated_history,
            "ci_logs": f"Critic AST validation failed: {exc}",
            "safety_report": {
                "test_integrity": "VERIFIED",
                "ast_valid": False,
                "lines_changed": lines_changed,
                "existing_tests_passed": True,
                "adversarial_tests_passed": False,
                "confidence_score": 0,
                "attack_hypothesis": "AST syntax verification failed.",
            },
            "trace_events": [
                _make_trace("critic", "FAILED", start, f"AST validation failed (retry {new_retry}/3)")
            ],
        }

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_path = Path(tmpdir)
        _copy_staged_patches(repo_dir, tmp_path, state, extra_patches=staged_patches)

        # 2. Deterministic SHA-256 anti-cheating test file integrity guard
        expected_hashes = state.get("test_hashes") or {}
        if _is_project_root(repo_dir) and state.get("test_file"):
            test_rel = Path(state["test_file"]).as_posix()
            current_hashes = {
                test_rel: hashlib.sha256((tmp_path / test_rel).read_bytes()).hexdigest()
            }
        else:
            current_hashes = hash_test_files(tmp_path)

        if current_hashes != expected_hashes:
            new_retry = state.get("retry_count", 0) + 1
            return {
                "test_status": "FAILED",
                "retry_count": new_retry,
                "ci_logs": "Anti-cheating guard failed: test file SHA-256 hash mismatch.",
                "safety_report": {
                    "test_integrity": "TAMPERED",
                    "ast_valid": True,
                    "lines_changed": lines_changed,
                    "existing_tests_passed": True,
                    "adversarial_tests_passed": False,
                    "confidence_score": 0,
                    "attack_hypothesis": "SHA-256 test integrity guard detected tampering.",
                },
                "trace_events": [
                    _make_trace("critic", "FAILED", start, "SHA-256 test integrity mismatch")
                ],
            }

        # 3. Generate adversarial boundary/edge-case tests via Gemini
        api_key = _require_api_key()
        related_blob = "\n\n".join(
            f"--- {rel} ---\n{content[:1200]}"
            for rel, content in list((state.get("context_files") or {}).items())[:2]
        )
        effective_test = state.get("test_file") or next(
            iter(state.get("test_hashes") or {}), "test_solution.py"
        )
        critic_prompt = f"""You are an Adversarial QA Critic reviewing a proposed Python patch.
Write 2-3 brand-new pytest test functions in a standalone file to stress-test boundary and edge cases of the patched code.

Strict rules:
- Use the EXACT same module import style shown in the existing test file ({effective_test}).
- Only test behaviors clearly specified in docstrings, type signatures, and existing tests—never invent unrequested `TypeError` checks or arbitrary new error messages.
- Use `pytest.approx(...)` when asserting floating-point results.
- Use clean pytest assertions (no external libraries).

--- Patched File: {state['target_file']} ---
{fixed_code[:12000]}

--- Existing Test File: {effective_test} ---
{state['test_contents'][:3000]}

{related_blob}
"""
        try:
            audit = _call_gemini_structured(api_key, critic_prompt, AdversarialAudit)
        except Exception as exc:
            score, breakdown, reason = _compute_genuine_confidence(
                test_integrity_verified=True,
                ast_valid=True,
                ground_truth_tests=ground_truth_tests,
                existing_tests_passed=True,
                existing_passed_count=existing_passed_count,
                adversarial_executed=False,
                adversarial_passed=False,
                adversarial_verified_count=0,
                lines_changed=lines_changed,
                retry_count=retry_count,
                full_repo_scope=not bool(_matching_subsuite_tests(tmp_path, state["target_file"])),
            )
            safety_report = {
                "test_integrity": "VERIFIED",
                "ast_valid": True,
                "lines_changed": lines_changed,
                "existing_tests_passed": True,
                "adversarial_tests_passed": False,
                "confidence_score": score,
                "score_breakdown": breakdown,
                "score_summary": reason,
                "attack_hypothesis": (
                    f"Deterministic AST & SHA-256 test checks passed; adversarial edge-case synthesis skipped ({type(exc).__name__})."
                ),
            }
            return {
                "test_status": "PASSED",
                "critic_report": None,
                "safety_report": safety_report,
                "trace_events": [
                    _make_trace(
                        "critic",
                        "PASSED",
                        start,
                        f"SHA-256 verified | Existing tests green (Adversarial synthesis timed out; Score: {score}/100)",
                    )
                ],
            }

        subsuite_tests = _matching_subsuite_tests(tmp_path, state["target_file"])
        full_repo_scope = not bool(subsuite_tests) and not bool(state.get("ignored_test_files"))
        adv_executed = False
        adv_passed = True
        adv_verified_count = 0
        adv_output = ""
        adv_skip_reason = ""

        def _execute_critic_tests(audit_obj: AdversarialAudit) -> tuple[bool, bool, int, str, str]:
            try:
                critic_code = _inject_missing_test_imports(audit_obj.edge_case_test_code)
                ast.parse(critic_code)
            except SyntaxError as exc:
                return False, True, 0, f"Critic test syntax skipped ({exc}).", f"SyntaxError: {exc}"

            ast_fn_count = _count_ast_test_functions(critic_code)
            if ast_fn_count == 0:
                return False, True, 0, "Critic generated zero pytest functions.", "No test_* functions generated."

            critic_test_rel = (
                Path(effective_test).parent / "test_critic_audit.py"
            ).as_posix()
            (tmp_path / critic_test_rel).write_text(
                critic_code.rstrip() + "\n", encoding="utf-8"
            )
            targets = _scoped_test_targets(repo_dir, tmp_path, state, extra_test=critic_test_rel)
            passed_flag, out_text = _run_pytest(
                tmp_path,
                test_targets=targets,
                python_executable=state.get("python_executable") or None,
            )
            if not passed_flag and _is_generated_test_broken(out_text, critic_test_rel):
                return False, True, 0, out_text, "Generated Critic test had an import/name error."

            total_passed, _ = _count_pytest_outcomes(out_text)
            extra_passed = max(0, total_passed - existing_passed_count)
            verified_cnt = (
                min(ast_fn_count, extra_passed)
                if extra_passed > 0
                else (ast_fn_count if passed_flag else 0)
            )
            return True, passed_flag, verified_cnt, out_text, ""

        adv_executed, adv_passed, adv_verified_count, adv_output, adv_skip_reason = _execute_critic_tests(audit)
        if not adv_executed and adv_skip_reason:
            repair_prompt = (
                f"{critic_prompt}\n"
                f"IMPORTANT: Your previous generated test failed to load ({adv_skip_reason}). "
                f"Fix the imports/syntax so `pytest` executes cleanly.\n"
            )
            try:
                audit = _call_gemini_structured(api_key, repair_prompt, AdversarialAudit)
                adv_executed, adv_passed, adv_verified_count, adv_output, adv_skip_reason = _execute_critic_tests(audit)
            except Exception:
                pass

    if adv_passed:
        score, breakdown, reason = _compute_genuine_confidence(
            test_integrity_verified=True,
            ast_valid=True,
            ground_truth_tests=ground_truth_tests,
            existing_tests_passed=True,
            existing_passed_count=existing_passed_count,
            adversarial_executed=adv_executed,
            adversarial_passed=adv_passed,
            adversarial_verified_count=adv_verified_count,
            lines_changed=lines_changed,
            retry_count=retry_count,
            full_repo_scope=full_repo_scope,
        )
        hypothesis = audit.attack_hypothesis
        if not adv_executed and adv_skip_reason:
            hypothesis = f"{hypothesis} (Adversarial test skipped: {adv_skip_reason})"
        safety_report = {
            "test_integrity": "VERIFIED",
            "ast_valid": True,
            "lines_changed": lines_changed,
            "existing_tests_passed": True,
            "adversarial_tests_passed": bool(adv_executed and adv_verified_count > 0),
            "confidence_score": score,
            "score_breakdown": breakdown,
            "score_summary": reason,
            "attack_hypothesis": hypothesis,
        }
        status_note = (
            f"SHA-256 verified | {adv_verified_count} edge-case test(s) passed (Score: {score}/100)"
            if adv_executed
            else f"SHA-256 verified | Existing tests green, adversarial skipped (Score: {score}/100)"
        )
        return {
            "test_status": "PASSED",
            "critic_report": audit.model_dump(),
            "safety_report": safety_report,
            "trace_events": [_make_trace("critic", "PASSED", start, status_note)],
        }

    # Allow 1 hardening retry on Critic failure; if Patcher already retried and existing tests pass
    # without an unhandled runtime crash, pass forward with a review warning instead of discarding.
    has_runtime_crash = any(
        err in adv_output
        for err in ("ZeroDivisionError", "IndexError", "KeyError", "AttributeError", "TypeError")
    )
    if retry_count >= 1 and not has_runtime_crash:
        record_rule_hit("CRITIC_CALIBRATION")
        score, breakdown, reason = _compute_genuine_confidence(
            test_integrity_verified=True,
            ast_valid=True,
            ground_truth_tests=ground_truth_tests,
            existing_tests_passed=True,
            existing_passed_count=existing_passed_count,
            adversarial_executed=True,
            adversarial_passed=False,
            adversarial_verified_count=0,
            lines_changed=lines_changed,
            retry_count=retry_count,
            full_repo_scope=full_repo_scope,
        )
        safety_report = {
            "test_integrity": "VERIFIED",
            "ast_valid": True,
            "lines_changed": lines_changed,
            "existing_tests_passed": True,
            "adversarial_tests_passed": False,
            "confidence_score": score,
            "score_breakdown": breakdown,
            "score_summary": reason,
            "attack_hypothesis": f"{audit.attack_hypothesis} (Review advisory: Critic assertion disagreed; existing suite passed.)",
        }
        return {
            "test_status": "PASSED",
            "critic_report": audit.model_dump(),
            "safety_report": safety_report,
            "trace_events": [
                _make_trace(
                    "critic",
                    "PASSED",
                    start,
                    f"SHA-256 verified | Existing tests green (Critic edge-case advisory; Score: {score}/100)",
                )
            ],
        }

    new_retry = retry_count + 1
    updated_history = list(state.get("patch_history", []))
    updated_history.append(
        {
            "attempt": new_retry,
            "source": "critic",
            "explanation": patch.get("explanation", ""),
            "fixed_code": fixed_code,
            "error": f"Adversarial Critic hypothesis: {audit.attack_hypothesis}\n{adv_output}",
        }
    )
    score, breakdown, reason = _compute_genuine_confidence(
        test_integrity_verified=True,
        ast_valid=True,
        ground_truth_tests=ground_truth_tests,
        existing_tests_passed=True,
        existing_passed_count=existing_passed_count,
        adversarial_executed=True,
        adversarial_passed=False,
        adversarial_verified_count=0,
        lines_changed=lines_changed,
        retry_count=new_retry,
        full_repo_scope=full_repo_scope,
    )
    safety_report = {
        "test_integrity": "VERIFIED",
        "ast_valid": True,
        "lines_changed": lines_changed,
        "existing_tests_passed": True,
        "adversarial_tests_passed": False,
        "confidence_score": score,
        "score_breakdown": breakdown,
        "score_summary": reason,
        "attack_hypothesis": audit.attack_hypothesis,
    }
    return {
        "test_status": "FAILED",
        "retry_count": new_retry,
        "patch_history": updated_history,
        "ci_logs": adv_output,
        "critic_report": audit.model_dump(),
        "safety_report": safety_report,
        "trace_events": [
            _make_trace(
                "critic",
                "FAILED",
                start,
                f"Adversarial edge-case failed (retry {new_retry}/3)",
            )
        ],
    }


def human_approval_node(state: AgentState) -> dict[str, Any]:
    """Pause execution via InterruptSignal until a human approves or rejects."""
    start = time.perf_counter()
    patch = state.get("current_patch") or {}
    staged_patches = state.get("staged_patches") or {}
    if len(staged_patches) > 1:
        names = sorted(staged_patches)
        target_label = f"{len(names)} files ({', '.join(names[:3])}{', ...' if len(names) > 3 else ''})"
    else:
        target_label = state.get("target_file", "")
    decision = state.get("_resume_value")
    if decision is None:
        raise InterruptSignal(
            {
                "diff": state.get("diff_text", ""),
                "explanation": patch.get("explanation", ""),
                "safety_report": state.get("safety_report"),
                "target_file": target_label,
            }
        )
    approved = str(decision).strip().lower() == "approve"
    status = "APPROVED" if approved else "REJECTED"
    summary = "Human approved patch" if approved else f"Human rejected patch ({decision})"
    return {
        "approved": approved,
        "trace_events": [_make_trace("human_approval", status, start, summary)],
    }


def finalize_node(state: AgentState) -> dict[str, Any]:
    """Write approved patch(es) to repo_dir, verify pytest, and save episodic memory."""
    start = time.perf_counter()
    repo_dir = _repo_root(state)
    patch = state.get("current_patch")
    staged_patches = dict(state.get("staged_patches") or {})
    if not patch and not staged_patches:
        test_hashes = state.get("test_hashes") or {}
        existing_passed_count, _ = _count_pytest_outcomes(state.get("ci_logs", ""))
        full_repo_scope = not bool(state.get("ignored_test_files"))
        ground_truth_tests = not bool(state.get("auto_hunt", False)) and bool(test_hashes)
        score, breakdown, reason = _compute_genuine_confidence(
            test_integrity_verified=bool(test_hashes),
            ast_valid=True,
            ground_truth_tests=ground_truth_tests,
            existing_tests_passed=True,
            existing_passed_count=existing_passed_count,
            adversarial_executed=False,
            adversarial_passed=False,
            adversarial_verified_count=0,
            lines_changed=0,
            retry_count=0,
            full_repo_scope=full_repo_scope,
        )
        safety_report = {
            "test_integrity": "VERIFIED" if test_hashes else "UNAVAILABLE",
            "ast_valid": True,
            "lines_changed": 0,
            "existing_tests_passed": True,
            "adversarial_tests_passed": False,
            "confidence_score": score,
            "score_breakdown": breakdown,
            "score_summary": reason,
            "attack_hypothesis": "Baseline repository suite already passed in triage; no patch required.",
        }
        return {
            "final_status": "ALREADY_PASSED",
            "safety_report": safety_report,
            "trace_events": [
                _make_trace("finalize", "PASSED", start, f"No patch needed; {existing_passed_count} test(s) green (Score: {score}/100)")
            ],
        }

    target_rel = state["target_file"]
    if not staged_patches and patch:
        staged_patches = {target_rel: patch["fixed_code"]}

    for rel, code in sorted(staged_patches.items()):
        out_path = repo_dir / rel
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(code.rstrip() + "\n", encoding="utf-8")

    targets = _scoped_test_targets(repo_dir, repo_dir, state)
    passed, output = _run_pytest(
        repo_dir,
        test_targets=targets,
        python_executable=state.get("python_executable") or None,
    )
    final_status = "HEALED" if passed else "FINAL_CHECK_FAILED"
    test_status = "PASSED" if passed else "FAILED"

    if passed:
        triage = state.get("triage_report") or {}
        err_type = triage.get("error_type", "TestFailure")
        root_cause = triage.get("error_summary", "Test failure")
        expl = (patch or {}).get("explanation", "")
        target_summary = (
            ", ".join(sorted(staged_patches)) if len(staged_patches) > 1 else target_rel
        )
        save_learned_fix(
            error_type=err_type,
            root_cause=root_cause,
            fix_pattern=expl,
            target_file=target_summary,
        )
        ast_syms = (state.get("research_report") or {}).get("ast_symbols") or {}
        ast_pat = ", ".join((ast_syms.get("functions") or ast_syms.get("classes") or [target_summary])[:6])
        source_kind = (
            "auto_synthesized"
            if state.get("auto_hunt")
            else ("repo_or_zip" if not _is_project_root(repo_dir) else "demo_or_custom")
        )
        upsert_learned_pattern(
            source_type=source_kind,
            error_signature=err_type,
            ast_pattern=ast_pat or target_summary,
            root_cause=root_cause or expl or "Test failure",
            verified_diff=state.get("diff_text", "") or expl,
        )
        if state.get("retry_count", 0) > 0:
            record_escalation_recovery(
                f"{err_type} {root_cause} {(state.get('ci_logs') or '')[:500]}"
            )

    scope_label = ", ".join(targets) if targets else "pytest"
    patched_label = (
        f"{len(staged_patches)} files ({', '.join(sorted(staged_patches)[:3])}{'...' if len(staged_patches) > 3 else ''})"
        if len(staged_patches) > 1
        else target_rel
    )
    summary = (
        f"Applied patch to {patched_label}, verified {scope_label}, saved to memory"
        if passed
        else f"Applied patch to {patched_label}, but final {scope_label} failed"
    )
    return {
        "ci_logs": output,
        "test_status": test_status,
        "final_status": final_status,
        "trace_events": [_make_trace("finalize", test_status, start, summary)],
    }


def escalate_node(state: AgentState) -> dict[str, Any]:
    """Report escalation when retries are exhausted, env blocked, or the human rejects the patch."""
    start = time.perf_counter()
    if state.get("approved") is False:
        final_status = "REJECTED_BY_HUMAN"
        summary = "Escalated: patch rejected by human reviewer"
    elif state.get("final_status") in ("ESCALATED_MAX_TURNS", "ESCALATED_TIME_BUDGET") and state.get("escalation_reason"):
        final_status = str(state["final_status"])
        summary = str(state["escalation_reason"])
    elif state.get("test_status") == "UNFIXABLE_ENV":
        final_status = "ESCALATED_ENV_DEPENDENCY"
        last_triage = next(
            (e.get("summary", "") for e in reversed(state.get("trace_events") or []) if e.get("node") == "triage"),
            "",
        )
        blocker_reason = next(
            (
                part.strip()
                for part in last_triage.split(" | ")
                if "Environment Guard:" in part or "Blocked by" in part or "Missing " in part
            ),
            last_triage.split(" | ")[0].strip() if last_triage else "",
        )
        summary = (
            f"Escalated ({blocker_reason})"
            if blocker_reason
            else "Escalated: repository requires uninstalled external packages in zero-install sandbox"
        )
    elif time.time() - float(state.get("started_at") or time.time()) > 85.0 and state.get("retry_count", 0) < 3:
        final_status = "ESCALATED_TIME_BUDGET"
        summary = f"Escalated: 85s soft time budget exceeded after {state.get('retry_count', 0)} retries"
    else:
        final_status = "ESCALATED_MAX_RETRIES"
        summary = f"Escalated: failed after {state.get('retry_count', 0)} retries"

    tail_lines = (state.get("ci_logs") or "").strip().splitlines()[-30:]
    escalation_tail = state.get("escalation_tail") or "\n".join(tail_lines)
    classify_and_record_failure(f"{final_status}\n{summary}\n{escalation_tail}")

    test_hashes = state.get("test_hashes") or {}
    retry_used = int(state.get("retry_count") or 0)
    prior_safety = state.get("safety_report") or {}
    ast_valid = bool(prior_safety.get("ast_valid", False))
    esc_score, esc_breakdown, esc_basis = _compute_genuine_confidence(
        test_integrity_verified=bool(test_hashes),
        ast_valid=ast_valid,
        ground_truth_tests=not bool(state.get("auto_hunt", False)) and bool(test_hashes),
        existing_tests_passed=False,
        existing_passed_count=0,
        adversarial_executed=False,
        adversarial_passed=False,
        adversarial_verified_count=0,
        lines_changed=int(prior_safety.get("lines_changed") or 0),
        retry_count=retry_used,
        full_repo_scope=not bool(state.get("ignored_test_files")),
    )
    if final_status == "ESCALATED_ENV_DEPENDENCY" and not test_hashes:
        esc_score = 0
    esc_safety_report = {
        "test_integrity": "VERIFIED" if test_hashes else "UNAVAILABLE",
        "ast_valid": ast_valid,
        "lines_changed": int(prior_safety.get("lines_changed") or 0),
        "existing_tests_passed": False,
        "adversarial_tests_passed": False,
        "confidence_score": esc_score,
        "score_breakdown": esc_breakdown,
        "score_summary": f"{esc_basis} | Escalated: {summary}",
        "attack_hypothesis": f"Escalation Gate ({final_status}): {summary}",
    }

    return {
        "final_status": final_status,
        "escalation_reason": summary,
        "escalation_tail": escalation_tail,
        "safety_report": esc_safety_report,
        "trace_events": [_make_trace("escalate", "ESCALATED", start, summary)],
    }
