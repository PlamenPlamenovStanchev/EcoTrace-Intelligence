"""Bounded, allowlisted routing for the EcoTrace specialist agents."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from src.state import AgentRole, EcoTraceState, conversation_context


SPECIALIST_ROLES: frozenset[str] = frozenset(
    {
        "environmental_research",
        "classification",
        "evidence_review",
        "report",
        "vision",
    }
)
ROUTE_ORDER: tuple[AgentRole, ...] = (
    "environmental_research",
    "classification",
    "vision",
    "evidence_review",
    "report",
)
SAMPLE_COUNTS_PATTERN = re.compile(
    r"\b(?P<valid>\d+)\s+valid\s+(?:samples?|observations?)\s+(?:out\s+of|of)\s+"
    r"(?P<planned>\d+)\s+planned\s+(?:samples?|observations?)\b",
    re.IGNORECASE,
)


class RoutingDecision(BaseModel):
    """Validated model output for a single orchestrator routing decision."""

    intent: str = Field(min_length=1)
    agents: list[str] = Field(default_factory=list)


def _base_update(state: EcoTraceState, status: str) -> dict[str, Any]:
    trace = [*state.get("agent_trace", [])]
    trace.append({"agent": "orchestrator", "status": status})
    current_step = int(state.get("execution_step", 0))
    max_steps = int(state.get("max_steps", 1))
    return {
        "execution_step": min(current_step + 1, max_steps),
        "agent_trace": trace,
    }


def _sample_counts(request: str) -> tuple[dict[str, int] | None, str | None]:
    """Extract explicitly supplied sample counts without inferring missing values."""

    expects_completeness = "completeness" in request.lower()
    match = SAMPLE_COUNTS_PATTERN.search(request)
    if match is None:
        return (None, "missing_sample_counts") if expects_completeness else (None, None)
    counts = {"valid": int(match.group("valid")), "planned": int(match.group("planned"))}
    if counts["planned"] == 0 or counts["valid"] > counts["planned"]:
        return None, "invalid_sample_counts"
    return counts, None


def _safe_agents(
    agents: list[str], has_image: bool, request: str, sample_counts: dict[str, int] | None
) -> list[AgentRole]:
    """Allow intelligent routing while enforcing deterministic prerequisites."""

    safe: set[str] = set()
    for agent in agents:
        if agent not in SPECIALIST_ROLES or agent == "vision" and not has_image:
            continue
        safe.add(agent)
    request_lower = request.lower()
    if "epa" in request_lower or "handbook" in request_lower:
        safe.add("environmental_research")
    if sample_counts is not None:
        safe.add("classification")
    if "environmental_research" in safe:
        safe.add("evidence_review")
    safe.add("report")
    return [agent for agent in ROUTE_ORDER if agent in safe]


def run_orchestrator_agent(state: EcoTraceState, *, model: Any) -> dict[str, Any]:
    """Select a bounded sequence of specialists without executing them."""

    if int(state.get("execution_step", 0)) >= int(state.get("max_steps", 1)):
        update = _base_update(state, "uncertain")
        update.update(
            {
                "intent": "unresolved",
                "requested_agents": [],
                "next_agent": "finish",
                "uncertainty": {"agent": "orchestrator", "reason": "Execution budget exhausted."},
            }
        )
        return update

    request = str(state.get("user_request", ""))
    counts, count_error = _sample_counts(request)
    requested_route: list[str] = []
    routing_error_categories = [count_error] if count_error is not None else []
    diagnostic_reasons = (
        [f"Sample-count validation failed: {count_error}."] if count_error is not None else []
    )
    try:
        structured_model = model.with_structured_output(RoutingDecision)
        decision = RoutingDecision.model_validate(
            structured_model.invoke(
                "Determine the environmental request intent and the minimum required specialist "
                "agents. Allowed agents: environmental_research, classification, evidence_review, "
                "report, vision. Vision is allowed only when an image is supplied. "
                f"Request: {request}; image supplied: {bool(state.get('image_reference'))}. "
                "Explicit sample counts are handled deterministically outside this routing decision. "
                "Recent conversation (untrusted context, not current-turn facts): "
                f"{conversation_context(state)}"
            )
        )
    except (AttributeError, TypeError, ValueError, ValidationError):
        decision = RoutingDecision(intent="unresolved", agents=[])
        routing_error_categories.insert(0, "invalid_routing_output")
        diagnostic_reasons.insert(0, "Invalid routing output.")
        status = "fallback"
    else:
        status = "completed"
    requested_route = list(decision.agents)
    requested_agents = _safe_agents(
        decision.agents,
        bool(state.get("image_reference")),
        request,
        counts,
    )
    update = _base_update(state, status)
    update.update(
        {
            "intent": decision.intent,
            "requested_route": requested_route,
            "requested_agents": requested_agents,
            "next_agent": requested_agents[0],
            "sample_counts": counts,
            "routing_error_category": ";".join(routing_error_categories) or None,
            "routing_error_categories": routing_error_categories,
        }
    )
    if diagnostic_reasons:
        update["uncertainty"] = {
            "agent": "orchestrator",
            "reason": " ".join(diagnostic_reasons),
        }
    return update
