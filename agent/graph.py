import os
import time
from collections.abc import Generator
from contextlib import contextmanager

from agent.autonomous_engine import autonomous_swe_node
from agent.engine import END, CompiledGraph, SqliteCheckpointer, StateGraph
from agent.nodes import (
    critic_node,
    escalate_node,
    finalize_node,
    human_approval_node,
    patcher_node,
    researcher_node,
    triage_node,
    verifier_node,
)
from agent.state import AgentState
from agent.storage import resolve_storage_path

DEFAULT_DB_PATH = resolve_storage_path("AEGIS_CHECKPOINTS_DB", "checkpoints.db")
MAX_RETRIES = 3
MAX_HEAL_BUDGET_SECONDS = float(os.getenv("AEGIS_SWE_MAX_WALL_TIME_SEC", "180.0"))


def engine_mode() -> str:
    """Return 'autonomous' (default ReAct SWE loop) or 'legacy' (classic 7-node pipeline)."""
    raw = os.getenv("AEGIS_ENGINE_MODE", "autonomous").strip().lower()
    return "legacy" if raw == "legacy" else "autonomous"


def _budget_exhausted(state: AgentState) -> bool:
    started = float(state.get("started_at") or 0.0)
    return bool(started and (time.time() - started) > MAX_HEAL_BUDGET_SECONDS)


def _route_after_autonomous_swe(state: AgentState) -> str:
    status = state.get("test_status")
    if status == "PASSED":
        return "finalize"
    if status == "VERIFIED":
        return "critic"
    return "escalate"


def _route_after_triage(state: AgentState) -> str:
    if state["test_status"] == "PASSED":
        return "finalize"
    if state["test_status"] == "UNFIXABLE_ENV":
        return "escalate"
    return "researcher"


def _route_after_verifier(state: AgentState) -> str:
    if state["test_status"] == "PASSED":
        return "critic"
    if state["test_status"] == "NEXT_TARGET":
        return "researcher"
    if state.get("retry_count", 0) < MAX_RETRIES and not _budget_exhausted(state):
        return "patcher"
    return "escalate"


def _route_after_critic_autonomous(state: AgentState) -> str:
    if state["test_status"] == "PASSED" or (state.get("staged_patches") and state.get("diff_text")):
        return "human_approval"
    if state.get("retry_count", 0) < 2 and not _budget_exhausted(state):
        return "autonomous_swe"
    return "escalate"


def _route_after_critic_legacy(state: AgentState) -> str:
    if state["test_status"] == "PASSED":
        return "human_approval"
    if state.get("retry_count", 0) < MAX_RETRIES and not _budget_exhausted(state):
        return "patcher"
    return "escalate"


def _route_after_approval(state: AgentState) -> str:
    if state.get("approved"):
        return "finalize"
    return "escalate"


def build_graph(
    checkpointer: SqliteCheckpointer | None = None,
    *,
    mode: str | None = None,
) -> CompiledGraph:
    """Build and compile the AegisCI StateGraph (Autonomous SWE Engine by default)."""
    active_mode = (mode or engine_mode()).strip().lower()
    builder = StateGraph(AgentState)

    if active_mode == "legacy":
        builder.add_node("triage", triage_node)
        builder.add_node("researcher", researcher_node)
        builder.add_node("patcher", patcher_node)
        builder.add_node("verifier", verifier_node)
        builder.add_node("critic", critic_node)
        builder.add_node("human_approval", human_approval_node)
        builder.add_node("finalize", finalize_node)
        builder.add_node("escalate", escalate_node)

        builder.set_entry_point("triage")
        builder.add_conditional_edges(
            "triage",
            _route_after_triage,
            {"finalize": "finalize", "researcher": "researcher", "escalate": "escalate"},
        )
        builder.add_edge("researcher", "patcher")
        builder.add_edge("patcher", "verifier")
        builder.add_conditional_edges(
            "verifier",
            _route_after_verifier,
            {
                "critic": "critic",
                "researcher": "researcher",
                "patcher": "patcher",
                "escalate": "escalate",
            },
        )
        builder.add_conditional_edges(
            "critic",
            _route_after_critic_legacy,
            {
                "human_approval": "human_approval",
                "patcher": "patcher",
                "escalate": "escalate",
            },
        )
    else:
        builder.add_node("autonomous_swe", autonomous_swe_node)
        builder.add_node("critic", critic_node)
        builder.add_node("human_approval", human_approval_node)
        builder.add_node("finalize", finalize_node)
        builder.add_node("escalate", escalate_node)

        builder.set_entry_point("autonomous_swe")
        builder.add_conditional_edges(
            "autonomous_swe",
            _route_after_autonomous_swe,
            {
                "finalize": "finalize",
                "critic": "critic",
                "escalate": "escalate",
            },
        )
        builder.add_conditional_edges(
            "critic",
            _route_after_critic_autonomous,
            {
                "human_approval": "human_approval",
                "autonomous_swe": "autonomous_swe",
                "escalate": "escalate",
            },
        )

    builder.add_conditional_edges(
        "human_approval",
        _route_after_approval,
        {"finalize": "finalize", "escalate": "escalate"},
    )
    builder.add_edge("finalize", END)
    builder.add_edge("escalate", END)

    return builder.compile(checkpointer=checkpointer)


@contextmanager
def open_compiled_graph(
    db_path: str | None = None,
    *,
    mode: str | None = None,
) -> Generator[CompiledGraph, None, None]:
    """Open SqliteCheckpointer and yield a compiled graph bound to checkpoints.db."""
    resolved = str(db_path) if db_path is not None else resolve_storage_path("AEGIS_CHECKPOINTS_DB", "checkpoints.db")
    with SqliteCheckpointer.from_conn_string(resolved) as checkpointer:
        yield build_graph(checkpointer=checkpointer, mode=mode)
