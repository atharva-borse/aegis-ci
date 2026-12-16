import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent.benchmarks import POPULAR_GITHUB_REPOS, load_github_benchmarks, upsert_github_benchmark

BASE_URL = "http://127.0.0.1:8000"
BENCH_USER_ID = "usr_000000000000a361"


def wait_for_health(timeout_s: float = 20.0) -> dict:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/api/health", timeout=4) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("Server did not respond on /api/health")


def post_json(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        f"{BASE_URL}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "X-Aegis-User-ID": BENCH_USER_ID,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        return json.loads(resp.read().decode("utf-8"))


def stream_until_status(
    thread_id: str,
    target_statuses: set[str],
    timeout_s: float = 150.0,
) -> dict:
    req = urllib.request.Request(f"{BASE_URL}/api/runs/{thread_id}/stream")
    deadline = time.perf_counter() + timeout_s
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        while time.perf_counter() < deadline:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            snap = json.loads(line[6:])
            if snap.get("status") in target_statuses:
                return snap
    raise TimeoutError(f"Run {thread_id} did not reach {target_statuses} within {timeout_s}s")


def run_single_repo(entry: dict[str, str], index: int, total: int) -> dict:
    slug = entry["repo"]
    repo_url = f"https://github.com/{slug}"
    t0 = time.perf_counter()
    print(f"[{index}/{total}] Testing {repo_url} ...", flush=True)

    for attempt in range(3):
        try:
            created = post_json("/api/runs", {"scenario_id": "github", "repo_url": repo_url, "install_deps": False})
            break
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            try:
                detail = json.loads(err_body).get("detail", err_body)
            except Exception:
                detail = err_body
            if exc.code == 429 and attempt < 2:
                time.sleep(3)
                continue
            elapsed = round(time.perf_counter() - t0, 2)
            record = {
                "repo": slug,
                "category": entry["category"],
                "stars": entry["stars"],
                "repo_url": repo_url,
                "status": "REJECTED",
                "final_status": f"HTTP_{exc.code}",
                "confidence_score": None,
                "score_summary": "",
                "tests_passed": 0,
                "test_files": 0,
                "py_files": 0,
                "elapsed_s": elapsed,
                "summary": str(detail)[:220],
            }
            upsert_github_benchmark(record)
            print(f"   -> HTTP {exc.code} in {elapsed}s: {detail[:120]}", flush=True)
            return record
        except Exception as exc:
            elapsed = round(time.perf_counter() - t0, 2)
            record = {
                "repo": slug,
                "category": entry["category"],
                "stars": entry["stars"],
                "repo_url": repo_url,
                "status": "ERROR",
                "final_status": "ERROR",
                "confidence_score": None,
                "score_summary": "",
                "tests_passed": 0,
                "test_files": 0,
                "py_files": 0,
                "elapsed_s": elapsed,
                "summary": str(exc)[:220],
            }
            upsert_github_benchmark(record)
            print(f"   -> ERROR in {elapsed}s: {exc}", flush=True)
            return record

    thread_id = created["thread_id"]
    try:
        snap = stream_until_status(
            thread_id,
            {"PAUSED_FOR_APPROVAL", "COMPLETED", "ESCALATED", "ERROR", "CANCELLED"},
            timeout_s=150.0,
        )
        if snap.get("status") == "PAUSED_FOR_APPROVAL":
            print(
                f"   -> PAUSED_FOR_APPROVAL target={snap.get('target_file')} "
                f"score={snap.get('safety_report', {}).get('confidence_score')} (approving...)",
                flush=True,
            )
            post_json(f"/api/runs/{thread_id}/decision", {"decision": "approve"})
            snap = stream_until_status(
                thread_id,
                {"COMPLETED", "ESCALATED", "ERROR", "CANCELLED"},
                timeout_s=75.0,
            )
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        record = {
            "repo": slug,
            "category": entry["category"],
            "stars": entry["stars"],
            "repo_url": repo_url,
            "thread_id": thread_id,
            "debug_id": created.get("debug_id", ""),
            "status": "ERROR",
            "final_status": "TIMEOUT",
            "confidence_score": None,
            "score_summary": "",
            "tests_passed": 0,
            "test_files": 0,
            "py_files": 0,
            "elapsed_s": elapsed,
            "summary": str(exc)[:220],
        }
        upsert_github_benchmark(record)
        print(f"   -> TIMEOUT/ERR in {elapsed}s: {exc}", flush=True)
        return record

    elapsed = round(time.perf_counter() - t0, 2)
    final_status = snap.get("final_status") or snap.get("status")
    safety = snap.get("safety_report") or {}
    traces = snap.get("trace_events") or []
    summary = (traces[-1].get("summary") if traces else "") or snap.get("error") or ""
    if snap.get("status") == "ERROR":
        upsert_github_benchmark(
            {
                "repo": slug,
                "category": entry["category"],
                "stars": entry["stars"],
                "repo_url": repo_url,
                "thread_id": thread_id,
                "debug_id": created.get("debug_id", ""),
                "status": "ERROR",
                "final_status": "ERROR",
                "confidence_score": None,
                "score_summary": "",
                "tests_passed": 0,
                "test_files": 0,
                "py_files": 0,
                "elapsed_s": elapsed,
                "summary": str(summary)[:220],
            }
        )
    print(
        f"   -> {final_status} score={safety.get('confidence_score')} elapsed={elapsed}s | {summary[:110]}",
        flush=True,
    )
    return {
        "repo": slug,
        "final_status": final_status,
        "confidence_score": safety.get("confidence_score"),
        "elapsed_s": elapsed,
        "summary": summary,
    }


def write_markdown_report(bench_data: dict, total_elapsed_s: float) -> None:
    catalog_slugs = {item["repo"].lower() for item in POPULAR_GITHUB_REPOS}
    order = {item["repo"].lower(): idx for idx, item in enumerate(POPULAR_GITHUB_REPOS)}
    repos = [
        r for r in (bench_data.get("repos") or [])
        if (r.get("repo") or "").lower() in catalog_slugs
    ]
    repos.sort(key=lambda r: order.get((r.get("repo") or "").lower(), 9999))
    scored = [int(r["confidence_score"]) for r in repos if r.get("confidence_score") is not None]
    healed = sum(1 for r in repos if r.get("final_status") == "HEALED")
    already_passed = sum(1 for r in repos if r.get("final_status") == "ALREADY_PASSED")
    env_blocked = sum(1 for r in repos if r.get("final_status") == "ESCALATED_ENV_DEPENDENCY")
    total_tests_passed = sum(int(r.get("tests_passed") or 0) for r in repos)
    avg_score = round(sum(scored) / len(scored), 1) if scored else 0.0
    sum_repo_elapsed = sum(float(r.get("elapsed_s") or 0.0) for r in repos)
    wall_s = total_elapsed_s if total_elapsed_s >= sum_repo_elapsed * 0.5 else sum_repo_elapsed
    lines = [
        "# 36 Popular GitHub Python Repositories Benchmark",
        "",
        (
            f"Summary: **{len(repos)} GitHub repositories tested** live through "
            f"AegisCI (`POST /api/runs`) in **{wall_s:.1f}s** — "
            f"**{healed + already_passed}** Passed/Healed "
            f"({healed} healed, {already_passed} baseline green), "
            f"**{env_blocked}** cleanly isolated by Environment Guard, "
            f"**{total_tests_passed:,}** sandbox tests verified, "
            f"average score **{avg_score}/100**."
        ),
        "",
        "| # | Repository | Category | Outcome | Score | Tests Passed | .py / Test Files | Elapsed (s) | Summary |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for idx, r in enumerate(repos, start=1):
        score_str = f"{r['confidence_score']}/100" if r.get("confidence_score") is not None else "-"
        summ = str(r.get("summary") or "").replace("|", "/").replace("\n", " ")[:110]
        lines.append(
            f"| {idx} | `{r.get('repo')}` | {r.get('category', '-')} | `{r.get('final_status', '-')}` | "
            f"{score_str} | {r.get('tests_passed', 0)} | {r.get('py_files', 0)} / {r.get('test_files', 0)} | "
            f"{r.get('elapsed_s', '-')} | {summ} |"
        )
    out_path = ROOT_DIR / "evals" / "github_benchmark_results.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 36 popular GitHub repo benchmarks through AegisCI")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip repos already recorded with a terminal non-TIMEOUT/ERROR outcome and re-run missing or errored repos.",
    )
    args = parser.parse_args()

    health = wait_for_health()
    print("SERVER_HEALTH:", health, flush=True)
    existing_map: dict[str, dict] = {}
    if args.resume:
        for rec in load_github_benchmarks().get("repos") or []:
            if rec.get("repo"):
                existing_map[rec["repo"].lower()] = rec

    t_all = time.perf_counter()
    total = len(POPULAR_GITHUB_REPOS)
    for idx, entry in enumerate(POPULAR_GITHUB_REPOS, start=1):
        prev = existing_map.get(entry["repo"].lower())
        if prev and prev.get("status") not in ("ERROR", None) and prev.get("final_status") != "TIMEOUT":
            print(f"[{idx}/{total}] Skipping completed {entry['repo']} ({prev.get('final_status')})", flush=True)
            continue
        run_single_repo(entry, idx, total)
    total_elapsed = time.perf_counter() - t_all
    bench_data = load_github_benchmarks()
    write_markdown_report(bench_data, total_elapsed)
    print("BENCHMARK_SUMMARY:", json.dumps(bench_data.get("summary"), indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
