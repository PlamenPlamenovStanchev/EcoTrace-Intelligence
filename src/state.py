"""Shared, checkpoint-compatible state for the future EcoTrace LangGraph workflow.

Only data belongs in graph state. API keys, model clients, database clients, and
tool instances remain runtime dependencies and must never be placed here.
"""

from typing import Annotated, Literal, TypeAlias, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


AgentRole: TypeAlias = Literal[
    "orchestrator",
    "environmental_research",
    "classification",
    "evidence_review",
    "report",
    "vision",
]
"""The six roles defined by the project blueprint."""

RouteTarget: TypeAlias = AgentRole | Literal["finish"]
JSONValue: TypeAlias = (
    str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]
)


class EcoTraceState(TypedDict, total=False):
    """Data exchanged by future StateGraph nodes.

    ``messages`` intentionally stores LangChain messages, which LangGraph
    checkpoint serializers support. All other fields use JSON-compatible values.
    """

    messages: Annotated[list[AnyMessage], add_messages]

    user_request: str
    image_reference: str | None
    intent: str | None
    next_agent: RouteTarget | None
    requested_route: list[str]
    requested_agents: list[AgentRole]
    sample_counts: dict[str, int] | None
    routing_error_category: str | None
    routing_error_categories: list[str]

    retrieved_evidence: list[dict[str, JSONValue]]
    source_metadata: list[dict[str, JSONValue]]
    environmental_classification: dict[str, JSONValue] | None
    completeness_result: dict[str, JSONValue] | None
    evidence_review: dict[str, JSONValue] | None
    uncertainty: dict[str, JSONValue] | None

    draft_report: str | None
    final_report: str | None
    approval_status: Literal["pending", "approved", "revision_requested", "rejected"]
    revision_request: str | None
    review_payload: dict[str, JSONValue] | None
    review_decision: Literal["approve", "reject", "revise"] | None
    revision_count: int
    max_revisions: int

    execution_step: int
    max_steps: int
    agent_trace: list[dict[str, JSONValue]]


def create_initial_state(
    user_request: str = "",
    image_reference: str | None = None,
    *,
    max_steps: int = 12,
) -> EcoTraceState:
    """Create a fresh request state without shared mutable defaults.

    ``max_steps`` supplies a simple execution bound for the future orchestrator.
    Validation and routing behavior belong to later graph implementation tasks.
    """

    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")

    return {
        "messages": [],
        "user_request": user_request,
        "image_reference": image_reference,
        "intent": None,
        "next_agent": "orchestrator",
        "requested_route": [],
        "requested_agents": [],
        "sample_counts": None,
        "routing_error_category": None,
        "routing_error_categories": [],
        "retrieved_evidence": [],
        "source_metadata": [],
        "environmental_classification": None,
        "completeness_result": None,
        "evidence_review": None,
        "uncertainty": None,
        "draft_report": None,
        "final_report": None,
        "approval_status": "pending",
        "revision_request": None,
        "review_payload": None,
        "review_decision": None,
        "revision_count": 0,
        "max_revisions": 2,
        "execution_step": 0,
        "max_steps": max_steps,
        "agent_trace": [],
    }


def conversation_context(state: EcoTraceState, *, max_messages: int = 6, max_characters: int = 2_000) -> str:
    """Return a compact, untrusted conversation window for model prompts."""

    if max_messages < 1 or max_characters < 1:
        raise ValueError("Conversation context limits must be positive")
    items: list[str] = []
    for message in state.get("messages", [])[-max_messages:]:
        content = str(message.content).strip()
        if content:
            items.append(f"{message.type}: {content}")
    return "\n".join(items)[-max_characters:]
