"""Executable, dependency-injected sequential LangGraph workflow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph

from src.agents import (
    run_classification_agent,
    run_evidence_review_agent,
    run_report_agent,
    run_research_agent,
    run_vision_agent,
)
from src.orchestrator import run_orchestrator_agent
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


def _error_update(state: EcoTraceState, agent: str, error: Exception) -> dict[str, Any]:
    trace = [*state.get("agent_trace", [])]
    trace.append({"agent": agent, "status": "error"})
    current_step = int(state.get("execution_step", 0))
    existing = state.get("uncertainty")
    prior_reason = existing.get("reason") if isinstance(existing, dict) else None
    reason = f"Agent error: {error}"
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
        except Exception as error:  # Keep a single agent failure inside the workflow.
            return _error_update(state, agent, error)

    return node


def _draft_report_node(state: EcoTraceState, model: Any) -> dict[str, Any]:
    """Keep report output explicitly unapproved until future HITL work."""

    update = run_report_agent(state, model=model)
    if "draft_report" in update:
        update["final_report"] = None
    return update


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


def build_graph(dependencies: GraphDependencies) -> Any:
    """Build and compile the six-role workflow with sequential conditional routing."""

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
    graph.add_edge("report", END)
    return graph.compile()
