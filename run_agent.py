import argparse
import sys
from pathlib import Path
from typing import Any

from agent.state import AgentState

TARGET_FILE = Path("buggy_math.py")
BACKUP_FILE = Path("buggy_math_broken.py")
TEST_FILE = Path("test_math.py")


def reset_demo() -> None:
    """Restore buggy_math.py from the clean broken reference copy."""
    if not BACKUP_FILE.exists():
        print(f"Cannot reset: {BACKUP_FILE} was not found.")
        sys.exit(1)

    TARGET_FILE.write_text(BACKUP_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"Reset {TARGET_FILE} from {BACKUP_FILE}. Ready to run the demo again.")


def print_trace_table(trace_events: list[dict[str, Any]]) -> None:
    """Pretty-print recorded node TraceEvents in a readable terminal table."""
    if not trace_events:
        return

    print("\n=== Trace Events ===")
    print(f"{'Node':<16} | {'Status':<10} | {'Latency':<10} | Summary")
    print("-" * 78)
    for event in trace_events:
        latency = f"{event['latency_ms']} ms"
        print(
            f"{event['node']:<16} | {event['status']:<10} | {latency:<10} | {event['summary']}"
        )


def make_initial_state() -> AgentState:
    """Create the starting AgentState for a healing run."""
    return {
        "repo_dir": ".",
        "user_id": "",
        "debug_id": "",
        "research_id": "",
        "research_report": None,
        "target_file": str(TARGET_FILE),
        "test_file": str(TEST_FILE),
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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Autonomous CI/CD Failure Healer (Step 3: LangGraph + SQLite + HITL)"
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Restore buggy_math.py from buggy_math_broken.py.",
    )
    parser.add_argument(
        "--thread-id",
        type=str,
        help="Thread ID for SQLite checkpoint persistence (e.g. demo-1).",
    )
    parser.add_argument(
        "--resume",
        choices=["approve", "reject"],
        help="Resume a paused checkpoint with human decision.",
    )
    args = parser.parse_args()

    if args.reset:
        reset_demo()
        return

    if not args.thread_id:
        parser.error("--thread-id is required unless --reset is specified.")

    from agent.engine import Command
    from agent.graph import open_compiled_graph

    config = {"configurable": {"thread_id": args.thread_id}}

    with open_compiled_graph() as graph:
        if args.resume:
            result = graph.invoke(Command(resume=args.resume), config=config)
        else:
            result = graph.invoke(make_initial_state(), config=config)

        print_trace_table(result.get("trace_events", []))

        payload = result.get("__interrupt__")
        if payload:
            print("\n=== Paused at Human Approval ===")
            print("Explanation:")
            print(payload.get("explanation", ""))
            print("\nProposed Unified Diff:")
            print(payload.get("diff", "(no diff)"))
            print("Next steps:")
            print(
                f"  Approve: .\\.venv\\Scripts\\python.exe -u run_agent.py --resume approve --thread-id {args.thread_id}"
            )
            print(
                f"  Reject:  .\\.venv\\Scripts\\python.exe -u run_agent.py --resume reject --thread-id {args.thread_id}"
            )
            return

        print(f"\n=== Run Complete ({result.get('final_status', 'DONE')}) ===")
        if result.get("ci_logs"):
            print(result["ci_logs"])


if __name__ == "__main__":
    main()
