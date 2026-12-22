import operator
from typing import Annotated, Any, Literal, TypedDict


class AgentState(TypedDict):
    """Shared state passed between nodes in the 7-stage CI healer workflow."""

    repo_dir: str
    user_id: str
    debug_id: str
    research_id: str
    research_report: dict[str, Any] | None
    target_file: str
    test_file: str
    auto_hunt: bool
    install_deps: bool
    python_executable: str
    env_cache_key: str
    test_hashes: dict[str, str]
    ignored_test_files: list[str]
    inspected_files: list[str]
    context_files: dict[str, str]
    ci_logs: str
    triage_report: dict[str, Any] | None
    file_contents: str
    test_contents: str
    current_patch: dict[str, Any] | None
    staged_patches: dict[str, str]
    staged_explanations: list[str]
    solved_test_files: list[str]
    diff_text: str
    patch_history: list[dict[str, Any]]
    memory_hits: list[dict[str, Any]]
    critic_report: dict[str, Any] | None
    safety_report: dict[str, Any] | None
    test_status: Literal["PENDING", "PASSED", "VERIFIED", "FAILED", "NEXT_TARGET", "UNFIXABLE_ENV"]
    retry_count: int
    approved: bool | None
    final_status: str
    escalation_reason: str
    escalation_tail: str
    started_at: float
    llm_usage: dict[str, Any]
    swe_trajectory: list[dict[str, Any]]
    verification_command: str
    trace_events: Annotated[list[dict[str, Any]], operator.add]
