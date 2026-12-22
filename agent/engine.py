from __future__ import annotations

import json
import operator
import sqlite3
import threading
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, get_type_hints

from agent.storage import resolve_storage_path

END = "__end__"


class InterruptSignal(Exception):
    """Raised by a node to pause graph execution and wait for human input."""

    def __init__(self, payload: Any) -> None:
        super().__init__("Graph execution interrupted for human approval.")
        self.payload = payload


class Command:
    """Resume instruction passed to CompiledGraph.invoke()."""

    def __init__(self, *, resume: Any) -> None:
        self.resume = resume


class SqliteCheckpointer:
    """Lightweight SQLite checkpointer storing workflow state by thread_id."""

    def __init__(self, db_path: str | None = None) -> None:
        resolved = str(db_path) if db_path is not None else resolve_storage_path("AEGIS_CHECKPOINTS_DB", "checkpoints.db")
        self.db_path = resolved
        if resolved != ":memory:":
            Path(resolved).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(resolved, check_same_thread=False)
        self._lock = threading.Lock()
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        with self._lock:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS checkpoints (
                    thread_id TEXT PRIMARY KEY,
                    next_node TEXT NOT NULL,
                    status TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    interrupt_json TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            self.conn.commit()

    @classmethod
    @contextmanager
    def from_conn_string(cls, db_path: str) -> Generator[SqliteCheckpointer, None, None]:
        """Context manager opening and closing a SqliteCheckpointer."""
        saver = cls(db_path)
        try:
            yield saver
        finally:
            saver.close()

    def __enter__(self) -> SqliteCheckpointer:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    def save(
        self,
        thread_id: str,
        next_node: str,
        status: str,
        state: dict[str, Any],
        interrupt_payload: Any = None,
    ) -> None:
        """Persist or overwrite the checkpoint for thread_id."""
        serializable_state = {
            k: v for k, v in state.items() if not str(k).startswith("_")
        }
        state_json = json.dumps(serializable_state)
        interrupt_json = (
            json.dumps(interrupt_payload) if interrupt_payload is not None else None
        )
        with self._lock:
            self.conn.execute(
                """
                INSERT INTO checkpoints (thread_id, next_node, status, state_json, interrupt_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(thread_id) DO UPDATE SET
                    next_node = excluded.next_node,
                    status = excluded.status,
                    state_json = excluded.state_json,
                    interrupt_json = excluded.interrupt_json,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (thread_id, next_node, status, state_json, interrupt_json),
            )
            self.conn.commit()

    def load(self, thread_id: str) -> dict[str, Any] | None:
        """Load the latest saved checkpoint for thread_id, or None if missing."""
        with self._lock:
            row = self.conn.execute(
                """
                SELECT next_node, status, state_json, interrupt_json
                FROM checkpoints
                WHERE thread_id = ?
                """,
                (thread_id,),
            ).fetchone()
        if row is None:
            return None

        next_node, status, state_json, interrupt_json = row
        return {
            "next_node": next_node,
            "status": status,
            "state": json.loads(state_json),
            "interrupt_payload": json.loads(interrupt_json)
            if interrupt_json is not None
            else None,
        }


def _find_add_fields(state_schema: Any) -> set[str]:
    """Inspect Annotated[..., operator.add] fields on a TypedDict schema."""
    if state_schema is None:
        return set()
    hints = get_type_hints(state_schema, include_extras=True)
    add_fields: set[str] = set()
    for field_name, hint in hints.items():
        metadata = getattr(hint, "__metadata__", ())
        if operator.add in metadata:
            add_fields.add(field_name)
    return add_fields


class CompiledGraph:
    """Executable state machine with SQLite checkpointing and interrupt/resume."""

    def __init__(
        self,
        *,
        nodes: dict[str, Callable[[dict[str, Any]], dict[str, Any]]],
        entry_point: str,
        edges: dict[str, str],
        conditional_edges: dict[
            str, tuple[Callable[[dict[str, Any]], str], dict[str, str] | None]
        ],
        add_fields: set[str],
        checkpointer: SqliteCheckpointer | None = None,
    ) -> None:
        self.nodes = nodes
        self.entry_point = entry_point
        self.edges = edges
        self.conditional_edges = conditional_edges
        self.add_fields = add_fields
        self.checkpointer = checkpointer

    def _merge_state(
        self, state: dict[str, Any], updates: dict[str, Any]
    ) -> dict[str, Any]:
        merged = dict(state)
        for key, value in updates.items():
            if key in self.add_fields and isinstance(merged.get(key), list):
                merged[key] = merged[key] + list(value)
            else:
                merged[key] = value
        return merged

    def _next_node(self, node_name: str, state: dict[str, Any]) -> str:
        if node_name in self.conditional_edges:
            router, mapping = self.conditional_edges[node_name]
            route_key = router(state)
            return mapping[route_key] if mapping else route_key
        return self.edges.get(node_name, END)

    def invoke(
        self,
        input_data: dict[str, Any] | Command | None = None,
        config: dict[str, Any] | None = None,
        *,
        resume_value: Any = None,
        on_update: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Run from entry_point or resume from a paused SQLite checkpoint."""
        thread_id = (config or {}).get("configurable", {}).get("thread_id", "default")
        if isinstance(input_data, Command):
            resume_value = input_data.resume

        if resume_value is not None:
            if not self.checkpointer:
                raise RuntimeError("Cannot resume without a SqliteCheckpointer.")
            saved = self.checkpointer.load(thread_id)
            if not saved:
                raise ValueError(f"No checkpoint found for thread_id='{thread_id}'.")
            if saved["status"] != "INTERRUPTED":
                raise ValueError(
                    f"Thread '{thread_id}' is not paused (status={saved['status']})."
                )
            state = dict(saved["state"])
            state["_resume_value"] = resume_value
            current_node = saved["next_node"]
        else:
            state = dict(input_data or {})
            current_node = self.entry_point

        while current_node != END:
            finished_node = current_node
            node_fn = self.nodes[finished_node]
            try:
                updates = node_fn(state)
            except InterruptSignal as exc:
                state.pop("_resume_value", None)
                if self.checkpointer:
                    self.checkpointer.save(
                        thread_id=thread_id,
                        next_node=finished_node,
                        status="INTERRUPTED",
                        state=state,
                        interrupt_payload=exc.payload,
                    )
                if on_update:
                    on_update(
                        {
                            "event_type": "interrupt",
                            "node": finished_node,
                            "interrupt_payload": exc.payload,
                            "state": dict(state),
                        }
                    )
                return {**state, "__interrupt__": exc.payload}

            state.pop("_resume_value", None)
            if updates:
                state = self._merge_state(state, updates)

            current_node = self._next_node(finished_node, state)
            if self.checkpointer:
                status = "COMPLETED" if current_node == END else "RUNNING"
                self.checkpointer.save(
                    thread_id=thread_id,
                    next_node=current_node,
                    status=status,
                    state=state,
                    interrupt_payload=None,
                )
            if on_update:
                on_update(
                    {
                        "event_type": "node",
                        "node": finished_node,
                        "next_node": current_node,
                        "state": dict(state),
                    }
                )

        if on_update:
            on_update({"event_type": "complete", "state": dict(state)})
        return state


class StateGraph:
    """Minimal pure-Python StateGraph builder mirroring LangGraph's core API."""

    def __init__(self, state_schema: Any = None) -> None:
        self.state_schema = state_schema
        self.nodes: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}
        self.edges: dict[str, str] = {}
        self.conditional_edges: dict[
            str, tuple[Callable[[dict[str, Any]], str], dict[str, str] | None]
        ] = {}
        self.entry_point: str | None = None

    def add_node(
        self, name: str, fn: Callable[[dict[str, Any]], dict[str, Any]]
    ) -> None:
        self.nodes[name] = fn

    def set_entry_point(self, name: str) -> None:
        self.entry_point = name

    def add_edge(self, src: str, dst: str) -> None:
        self.edges[src] = dst

    def add_conditional_edges(
        self,
        src: str,
        router: Callable[[dict[str, Any]], str],
        mapping: dict[str, str] | None = None,
    ) -> None:
        self.conditional_edges[src] = (router, mapping)

    def compile(
        self, checkpointer: SqliteCheckpointer | None = None
    ) -> CompiledGraph:
        if not self.entry_point:
            raise ValueError("Graph entry point must be set before compiling.")
        if self.entry_point not in self.nodes:
            raise ValueError(f"Unknown entry point '{self.entry_point}'.")
        return CompiledGraph(
            nodes=dict(self.nodes),
            entry_point=self.entry_point,
            edges=dict(self.edges),
            conditional_edges=dict(self.conditional_edges),
            add_fields=_find_add_fields(self.state_schema),
            checkpointer=checkpointer,
        )
