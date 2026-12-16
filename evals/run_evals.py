import os
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from agent.engine import Command
from agent.graph import open_compiled_graph
from agent.state import AgentState

RESULTS_PATH = ROOT_DIR / "evals" / "latest_results.md"

BENCHMARKS: list[dict[str, Any]] = [
    {
        "case": "multi_file_checkout (approve)",
        "scenario_dir": ROOT_DIR / "demos" / "multi_file_checkout",
        "target_file": "",
        "expected_target": "utils/discounts.py",
        "test_file": "tests/test_checkout.py",
        "decision": "approve",
        "expected_final": "HEALED",
    },
    {
        "case": "zero_division (approve)",
        "scenario_dir": ROOT_DIR / "demos" / "zero_division",
        "target_file": "calculator.py",
        "expected_target": "calculator.py",
        "test_file": "test_calculator.py",
        "decision": "approve",
        "expected_final": "HEALED",
    },
    {
        "case": "off_by_one (approve)",
        "scenario_dir": ROOT_DIR / "demos" / "off_by_one",
        "target_file": "pricing.py",
        "expected_target": "pricing.py",
        "test_file": "test_pricing.py",
        "decision": "approve",
        "expected_final": "HEALED",
    },
    {
        "case": "unfixable_escalation",
        "scenario_dir": ROOT_DIR / "demos" / "unfixable_escalation",
        "target_file": "impossible.py",
        "expected_target": "impossible.py",
        "test_file": "test_impossible.py",
        "decision": None,
        "expected_final": "ESCALATED_MAX_RETRIES",
    },
    {
        "case": "zero_division (reject)",
        "scenario_dir": ROOT_DIR / "demos" / "zero_division",
        "target_file": "calculator.py",
        "expected_target": "calculator.py",
        "test_file": "test_calculator.py",
        "decision": "reject",
        "expected_final": "REJECTED_BY_HUMAN",
    },
]


def _make_initial_state(
    workspace_dir: Path,
    target_file: str,
    test_file: str,
) -> AgentState:
    return {
        "repo_dir": str(workspace_dir),
        "user_id": "",
        "debug_id": "",
        "research_id": "",
        "research_report": None,
        "target_file": target_file,
        "test_file": test_file,
        "auto_hunt": False,
        "install_deps": False,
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
        "trace_events": [],
    }


def run_case(spec: dict[str, Any], db_path: Path) -> dict[str, Any]:
    """Execute one end-to-end eval case inside an isolated temp workspace."""
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="ci_eval_") as tmpdir:
        workspace = Path(tmpdir)
        shutil.copytree(spec["scenario_dir"], workspace, dirs_exist_ok=True)
        expected_target_path = workspace / spec["expected_target"]
        before_bytes = expected_target_path.read_bytes()

        thread_id = f"eval-{uuid.uuid4().hex[:8]}"
        config = {"configurable": {"thread_id": thread_id}}
        initial = _make_initial_state(workspace, spec["target_file"], spec["test_file"])

        with open_compiled_graph(str(db_path)) as graph:
            result = graph.invoke(initial, config=config)
            if "__interrupt__" in result and spec["decision"] is not None:
                result = graph.invoke(Command(resume=spec["decision"]), config=config)

        elapsed_s = round(time.perf_counter() - start, 2)
        after_bytes = expected_target_path.read_bytes()

        final_status = result.get("final_status", "")
        retry_count = result.get("retry_count", 0)
        safety = result.get("safety_report") or {}
        critic_passed = bool(safety.get("adversarial_tests_passed", False))
        test_integrity = safety.get("test_integrity", "N/A")
        confidence = safety.get("confidence_score", "-")
        discovered_target = result.get("target_file", "")

        passed = final_status == spec["expected_final"]
        if spec["expected_final"] == "HEALED":
            passed = (
                passed
                and critic_passed
                and test_integrity == "VERIFIED"
                and discovered_target == spec["expected_target"]
            )
        elif spec["expected_final"] == "ESCALATED_MAX_RETRIES":
            passed = passed and retry_count == 3
        elif spec["expected_final"] == "REJECTED_BY_HUMAN":
            passed = passed and (before_bytes == after_bytes)

        return {
            "case": spec["case"],
            "outcome": "PASS" if passed else "FAIL",
            "final_status": final_status,
            "target_file": discovered_target,
            "retries": retry_count,
            "critic": "PASSED" if critic_passed else ("N/A" if not safety else "FAILED"),
            "integrity": test_integrity,
            "confidence": confidence,
            "memory_hits": len(result.get("memory_hits") or []),
            "duration_s": elapsed_s,
        }


def write_results(rows: list[dict[str, Any]], total_s: float) -> None:
    passed_count = sum(1 for r in rows if r["outcome"] == "PASS")
    lines = [
        "# Evaluation Benchmark Results",
        "",
        f"Summary: **{passed_count}/{len(rows)} cases passed** in **{total_s:.2f}s**.",
        "",
        "| Case | Outcome | Final Status | Target File | Retries | Critic | Test Guard | Confidence | Memory Hits | Duration (s) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['case']} | {r['outcome']} | `{r['final_status']}` | `{r['target_file']}` | "
            f"{r['retries']} | {r['critic']} | {r['integrity']} | {r['confidence']} | "
            f"{r['memory_hits']} | {r['duration_s']:.2f} |"
        )
    lines.append("")
    RESULTS_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    eval_start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="ci_eval_dbs_") as tmp_dbs:
        checkpoint_db = Path(tmp_dbs) / "eval_checkpoints.db"
        memory_db = Path(tmp_dbs) / "eval_memory.db"
        os.environ["FIX_MEMORY_DB"] = str(memory_db)

        rows: list[dict[str, Any]] = []
        for spec in BENCHMARKS:
            print(f"Running eval: {spec['case']}...")
            row = run_case(spec, checkpoint_db)
            rows.append(row)
            print(
                f"  -> {row['outcome']} | status={row['final_status']} | "
                f"target={row['target_file']} | retries={row['retries']} | "
                f"critic={row['critic']} | {row['duration_s']}s"
            )

    total_s = time.perf_counter() - eval_start
    write_results(rows, total_s)
    print(f"\nSaved benchmark report to {RESULTS_PATH}")

    if any(r["outcome"] != "PASS" for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
