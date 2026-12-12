"""Executable, dependency-injected sequential LangGraph workflow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.agents import (
    run_classification_agent,
    run_evidence_review_agent,
    run_report_agent,
    run_report_revision,
    run_research_agent,
    run_vision_agent,
)
from src.orchestrator import run_orchestrator_agent
from src.review import create_review_payload, validate_review_resume
from src.state import EcoTraceState, RouteTarget


@dataclass(frozen=True)
class GraphDependencies:
    """Runtime dependencies intentionally kept outside checkpoint state."""

    orchestrator_model: Any
    research_model: Any
    classification_model: Any
    evidence_review_model: Any
    report_model: Any
    vision_model: Any
    retrieval_tool: Any
    completeness_tool: Any


def _error_update(state: EcoTraceState, agent: str) -> dict[str, Any]:
    trace = [*state.get("agent_trace", [])]
    trace.append({"agent": agent, "status": "error"})
    current_step = int(state.get("execution_step", 0))
    existing = state.get("uncertainty")
    prior_reason = existing.get("reason") if isinstance(existing, dict) else None
    reason = "Agent error: operation could not be completed."
    if isinstance(prior_reason, str):
        reason = f"{prior_reason} {reason}"
    return {
        "execution_step": min(current_step + 1, int(state.get("max_steps", 1))),
        "agent_trace": trace,
        "uncertainty": {"agent": agent, "reason": reason},
    }


def _agent_node(
    agent: str, function: Callable[[EcoTraceState], dict[str, Any]]
) -> Callable[[EcoTraceState], dict[str, Any]]:
    def node(state: EcoTraceState) -> dict[str, Any]:
        try:
            return function(state)
        except Exception:  # Keep a single agent failure inside the workflow.
            return _error_update(state, agent)

    return node


def _draft_report_node(state: EcoTraceState, model: Any) -> dict[str, Any]:
    """Keep report output explicitly unapproved until future HITL work."""

    update = run_report_agent(state, model=model)
    if "draft_report" in update:
        update["final_report"] = None
        update["messages"] = [AIMessage(content=str(update["draft_report"]))]
    return update


def _human_review_node(state: EcoTraceState) -> dict[str, Any]:
    """Suspend for an explicit human decision without side effects before resume."""

    draft = state.get("draft_report")
    if not isinstance(draft, str) or not draft.strip():
        existing = state.get("uncertainty")
        prior_reason = existing.get("reason") if isinstance(existing, dict) else None
        reason = "No draft report is available for review."
        if isinstance(prior_reason, str):
            reason = f"{prior_reason} {reason}"
        return {
            "approval_status": "rejected",
            "final_report": None,
            "review_decision": "reject",
            "uncertainty": {
                "agent": "human_review",
                "reason": reason,
            },
        }
    payload = create_review_payload(state)
    decision, feedback = validate_review_resume(interrupt(payload), payload["review_id"])
    if decision == "approve":
        return {
            "approval_status": "approved",
            "final_report": draft,
            "review_payload": payload,
            "review_decision": decision,
        }
    if decision == "revise":
        return {
            "approval_status": "revision_requested",
            "final_report": None,
            "review_payload": payload,
            "review_decision": decision,
            "revision_request": feedback,
        }
    return {
        "approval_status": "rejected",
        "final_report": None,
        "review_payload": payload,
        "review_decision": decision,
    }


def _revision_report_node(state: EcoTraceState, model: Any) -> dict[str, Any]:
    """Create one bounded revision; failures return the existing draft to review."""

    revision_count = int(state.get("revision_count", 0))
    if revision_count >= int(state.get("max_revisions", 2)):
        return {
            "approval_status": "pending",
            "final_report": None,
            "review_decision": None,
            "uncertainty": {
                "agent": "report",
                "reason": "Revision limit exhausted; approve or reject the current draft.",
            },
        }
    update = run_report_revision(state, model=model)
    update["revision_count"] = revision_count + 1
    update["approval_status"] = "pending"
    update["review_decision"] = None
    update["revision_request"] = None
    update["final_report"] = None
    if isinstance(update.get("draft_report"), str):
        update["messages"] = [AIMessage(content=update["draft_report"])]
    return update


def _after_review(state: EcoTraceState) -> str:
    return "revision_report" if state.get("review_decision") == "revise" else "finish"


def next_specialist(state: EcoTraceState) -> RouteTarget:
    """Choose the first requested specialist that has not already run."""

    completed = {
        str(entry.get("agent"))
        for entry in state.get("agent_trace", [])
        if entry.get("agent") != "orchestrator"
    }
    for agent in state.get("requested_agents", []):
        if agent not in completed:
            return agent
    return "finish"


def build_graph(
    dependencies: GraphDependencies,
    *,
    checkpointer: Any | None = None,
    hitl_enabled: bool = False,
) -> Any:
    """Build the workflow with optional process-local checkpoint memory.

    Omitting ``checkpointer`` and ``hitl_enabled`` retains stateless behavior.
    HITL requires a checkpoint-capable graph. ``InMemorySaver`` is process-local,
    not durable storage.
    """

    if hitl_enabled and checkpointer is None:
        raise ValueError("hitl_enabled requires a checkpointer")
    graph = StateGraph(EcoTraceState)
    graph.add_node(
        "orchestrator",
        _agent_node(
            "orchestrator",
            lambda state: run_orchestrator_agent(state, model=dependencies.orchestrator_model),
        ),
    )
    graph.add_node(
        "environmental_research",
        _agent_node(
            "environmental_research",
            lambda state: run_research_agent(
                state, model=dependencies.research_model, retrieval_tool=dependencies.retrieval_tool
            ),
        ),
    )
    graph.add_node(
        "classification",
        _agent_node(
            "classification",
            lambda state: run_classification_agent(
                state,
                model=dependencies.classification_model,
                completeness_tool=dependencies.completeness_tool,
            ),
        ),
    )
    graph.add_node(
        "vision",
        _agent_node("vision", lambda state: run_vision_agent(state, model=dependencies.vision_model)),
    )
    graph.add_node(
        "evidence_review",
        _agent_node(
            "evidence_review",
            lambda state: run_evidence_review_agent(state, model=dependencies.evidence_review_model),
        ),
    )
    graph.add_node(
        "report",
        _agent_node("report", lambda state: _draft_report_node(state, dependencies.report_model)),
    )
    if hitl_enabled:
        graph.add_node("human_review", _human_review_node)
        graph.add_node(
            "revision_report",
            _agent_node("report", lambda state: _revision_report_node(state, dependencies.report_model)),
        )

    routes = {
        "environmental_research": "environmental_research",
        "classification": "classification",
        "vision": "vision",
        "evidence_review": "evidence_review",
        "report": "report",
        "finish": END,
    }
    graph.add_edge(START, "orchestrator")
    graph.add_conditional_edges("orchestrator", next_specialist, routes)
    for agent in (
        "environmental_research",
        "classification",
        "vision",
        "evidence_review",
    ):
        graph.add_conditional_edges(agent, next_specialist, routes)
    graph.add_edge("report", "human_review" if hitl_enabled else END)
    if hitl_enabled:
        graph.add_conditional_edges(
            "human_review", _after_review, {"revision_report": "revision_report", "finish": END}
        )
        graph.add_edge("revision_report", "human_review")
    return graph.compile(checkpointer=checkpointer)
