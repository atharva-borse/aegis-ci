import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.storage import get_data_dir

_BENCH_LOCK = threading.Lock()

# 36 widely used public Python GitHub repositories spanning web, async, CLI, testing, parsing, and utilities.
POPULAR_GITHUB_REPOS: list[dict[str, str]] = [
    {"repo": "tiangolo/fastapi", "category": "Web Framework", "stars": "80k+"},
    {"repo": "pallets/flask", "category": "Web Framework", "stars": "68k+"},
    {"repo": "psf/requests", "category": "HTTP Client", "stars": "52k+"},
    {"repo": "psf/black", "category": "Code Formatter", "stars": "39k+"},
    {"repo": "Textualize/rich", "category": "Terminal UI", "stars": "50k+"},
    {"repo": "fastapi/typer", "category": "CLI Framework", "stars": "16k+"},
    {"repo": "pydantic/pydantic", "category": "Data Validation", "stars": "22k+"},
    {"repo": "pytest-dev/pytest", "category": "Test Framework", "stars": "12k+"},
    {"repo": "encode/httpx", "category": "Async HTTP", "stars": "13k+"},
    {"repo": "encode/starlette", "category": "ASGI Toolkit", "stars": "10k+"},
    {"repo": "encode/uvicorn", "category": "ASGI Server", "stars": "9k+"},
    {"repo": "urllib3/urllib3", "category": "HTTP Pool", "stars": "3.8k+"},
    {"repo": "pallets/click", "category": "CLI Framework", "stars": "16k+"},
    {"repo": "pallets/jinja", "category": "Templating", "stars": "10k+"},
    {"repo": "pallets/werkzeug", "category": "WSGI Utility", "stars": "6.6k+"},
    {"repo": "pallets/markupsafe", "category": "HTML Escaping", "stars": "0.6k+"},
    {"repo": "pallets/itsdangerous", "category": "Crypto Signing", "stars": "2.6k+"},
    {"repo": "tqdm/tqdm", "category": "Progress Bar", "stars": "29k+"},
    {"repo": "Delgan/loguru", "category": "Logging", "stars": "20k+"},
    {"repo": "theskumar/python-dotenv", "category": "Env Config", "stars": "7.5k+"},
    {"repo": "marshmallow-code/marshmallow", "category": "Serialization", "stars": "7k+"},
    {"repo": "more-itertools/more-itertools", "category": "Itertools", "stars": "3.6k+"},
    {"repo": "pypa/packaging", "category": "Packaging", "stars": "0.6k+"},
    {"repo": "chardet/chardet", "category": "Encoding Detect", "stars": "2.4k+"},
    {"repo": "astanin/python-tabulate", "category": "Table Format", "stars": "2.1k+"},
    {"repo": "bottlepy/bottle", "category": "Micro Web", "stars": "8.5k+"},
    {"repo": "dbader/schedule", "category": "Job Scheduler", "stars": "11k+"},
    {"repo": "tartley/colorama", "category": "ANSI Colors", "stars": "3.8k+"},
    {"repo": "jd/tenacity", "category": "Retry Library", "stars": "7k+"},
    {"repo": "arrow-py/arrow", "category": "Date/Time", "stars": "8.9k+"},
    {"repo": "agronholm/anyio", "category": "Async Compat", "stars": "1.9k+"},
    {"repo": "hynek/structlog", "category": "Structured Log", "stars": "3.4k+"},
    {"repo": "jmespath/jmespath.py", "category": "JSON Query", "stars": "1.8k+"},
    {"repo": "mahmoud/boltons", "category": "Stdlib Utils", "stars": "6.6k+"},
    {"repo": "python-hyper/h11", "category": "HTTP/1.1 State", "stars": "0.7k+"},
    {"repo": "jawah/charset_normalizer", "category": "Charset Detect", "stars": "1.5k+"},
]


def _benchmark_file() -> Path:
    base = get_data_dir()
    return base / "github_benchmarks.json"


def normalize_repo_slug(repo_url: str) -> str:
    cleaned = (repo_url or "").strip().rstrip("/")
    if cleaned.startswith("https://github.com/"):
        parts = cleaned[len("https://github.com/") :].split("/")
        if len(parts) >= 2:
            repo_name = parts[1][:-4] if parts[1].endswith(".git") else parts[1]
            return f"{parts[0]}/{repo_name}"
    return cleaned


def _compute_summary(repos: list[dict[str, Any]], generated_at: str) -> dict[str, Any]:
    total = len(repos)
    scored = [
        int(r["confidence_score"])
        for r in repos
        if r.get("confidence_score") is not None
    ]
    healed = sum(1 for r in repos if r.get("final_status") == "HEALED")
    already_passed = sum(1 for r in repos if r.get("final_status") == "ALREADY_PASSED")
    env_blocked = sum(1 for r in repos if r.get("final_status") == "ESCALATED_ENV_DEPENDENCY")
    escalated_other = sum(
        1
        for r in repos
        if str(r.get("final_status") or "").startswith("ESCALATED")
        and r.get("final_status") != "ESCALATED_ENV_DEPENDENCY"
    )
    errored = sum(1 for r in repos if r.get("status") in ("ERROR", "REJECTED"))
    avg_score = round(sum(scored) / len(scored), 1) if scored else 0.0
    total_tests_passed = sum(int(r.get("tests_passed") or 0) for r in repos)
    return {
        "total_repos": total,
        "catalog_size": len(POPULAR_GITHUB_REPOS),
        "healed": healed,
        "already_passed": already_passed,
        "passed_or_healed": healed + already_passed,
        "env_blocked": env_blocked,
        "escalated_other": escalated_other,
        "errored": errored,
        "scored_count": len(scored),
        "avg_score": avg_score,
        "total_tests_passed": total_tests_passed,
        "generated_at": generated_at,
    }


def load_github_benchmarks() -> dict[str, Any]:
    path = _benchmark_file()
    with _BENCH_LOCK:
        if not path.is_file():
            return {
                "summary": _compute_summary([], ""),
                "repos": [],
                "catalog": POPULAR_GITHUB_REPOS,
            }
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {
                "summary": _compute_summary([], ""),
                "repos": [],
                "catalog": POPULAR_GITHUB_REPOS,
            }
        repos = payload.get("repos") or []
        generated_at = payload.get("generated_at") or ""
        return {
            "summary": _compute_summary(repos, generated_at),
            "repos": repos,
            "catalog": POPULAR_GITHUB_REPOS,
        }


def save_github_benchmarks(repos: list[dict[str, Any]]) -> dict[str, Any]:
    path = _benchmark_file()
    generated_at = datetime.now(timezone.utc).isoformat()
    with _BENCH_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "generated_at": generated_at,
            "summary": _compute_summary(repos, generated_at),
            "repos": repos,
        }
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data


def upsert_github_benchmark(record: dict[str, Any]) -> None:
    slug = record.get("repo") or normalize_repo_slug(record.get("repo_url", ""))
    if not slug:
        return
    known = {item["repo"].lower(): item for item in POPULAR_GITHUB_REPOS}
    meta = known.get(slug.lower())
    path = _benchmark_file()
    with _BENCH_LOCK:
        existing: list[dict[str, Any]] = []
        if path.is_file():
            try:
                existing = json.loads(path.read_text(encoding="utf-8")).get("repos") or []
            except Exception:
                existing = []

        merged_record = {
            "repo": meta["repo"] if meta else slug,
            "category": record.get("category") or (meta["category"] if meta else "GitHub Repo"),
            "stars": record.get("stars") or (meta["stars"] if meta else "-"),
            "repo_url": record.get("repo_url") or f"https://github.com/{slug}",
            **record,
        }
        updated = [r for r in existing if (r.get("repo") or "").lower() != slug.lower()]
        updated.append(merged_record)
        order = {item["repo"].lower(): idx for idx, item in enumerate(POPULAR_GITHUB_REPOS)}
        updated.sort(key=lambda r: (order.get((r.get("repo") or "").lower(), 9999), r.get("repo") or ""))
        generated_at = datetime.now(timezone.utc).isoformat()
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "generated_at": generated_at,
            "summary": _compute_summary(updated, generated_at),
            "repos": updated,
        }
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
