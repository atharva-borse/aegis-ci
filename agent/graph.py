import time
from collections.abc import Generator
from contextlib import contextmanager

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
MAX_HEAL_BUDGET_SECONDS = 180.0


def _budget_exhausted(state: AgentState) -> bool:
    started = float(state.get("started_at") or 0.0)
    return bool(started and (time.time() - started) > MAX_HEAL_BUDGET_SECONDS)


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


def _route_after_critic(state: AgentState) -> str:
    if state["test_status"] == "PASSED":
        return "human_approval"
    if state.get("retry_count", 0) < MAX_RETRIES and not _budget_exhausted(state):
        return "patcher"
    return "escalate"


def _route_after_approval(state: AgentState) -> str:
    if state.get("approved"):
        return "finalize"
    return "escalate"


def build_graph(checkpointer: SqliteCheckpointer | None = None) -> CompiledGraph:
    """Build and compile the 7-stage CI/CD failure healer StateGraph."""
    builder = StateGraph(AgentState)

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
        _route_after_critic,
        {
            "human_approval": "human_approval",
            "patcher": "patcher",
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
) -> Generator[CompiledGraph, None, None]:
    """Open SqliteCheckpointer and yield a compiled graph bound to checkpoints.db."""
    resolved = str(db_path) if db_path is not None else resolve_storage_path("AEGIS_CHECKPOINTS_DB", "checkpoints.db")
    with SqliteCheckpointer.from_conn_string(resolved) as checkpointer:
        yield build_graph(checkpointer=checkpointer)
