"""Offline routing tests for the orchestrator agent."""

from typing import Any

from src.orchestrator import run_orchestrator_agent
from src.state import create_initial_state


class FakeRoutingModel:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls = 0

    def with_structured_output(self, _: type[Any]) -> "FakeRoutingModel":
        return self

    def invoke(self, _: str) -> Any:
        self.calls += 1
        return self.response


def test_orchestrator_routes_research_then_report() -> None:
    update = run_orchestrator_agent(
        create_initial_state("What does the EPA handbook say?"),
        model=FakeRoutingModel({"intent": "handbook question", "agents": ["environmental_research"]}),
    )

    assert update["requested_agents"] == ["environmental_research", "evidence_review", "report"]
    assert update["next_agent"] == "environmental_research"


def test_orchestrator_removes_vision_without_image() -> None:
    update = run_orchestrator_agent(
        create_initial_state("Analyze this observation"),
        model=FakeRoutingModel({"intent": "image analysis", "agents": ["vision", "classification"]}),
    )

    assert update["requested_agents"] == ["classification", "report"]


def test_orchestrator_keeps_vision_with_image() -> None:
    update = run_orchestrator_agent(
        create_initial_state("Analyze image", image_reference="approved-image-token"),
        model=FakeRoutingModel({"intent": "image analysis", "agents": ["vision"]}),
    )

    assert update["requested_agents"] == ["vision", "report"]


def test_orchestrator_handles_malformed_output_safely() -> None:
    update = run_orchestrator_agent(
        create_initial_state("Route safely"), model=FakeRoutingModel({"agents": "not-a-list"})
    )

    assert update["requested_agents"] == ["report"]
    assert update["next_agent"] == "report"
    assert "Invalid routing output" in update["uncertainty"]["reason"]


def test_orchestrator_stops_when_execution_budget_is_exhausted() -> None:
    state = create_initial_state("Route")
    state["execution_step"] = state["max_steps"]
    model = FakeRoutingModel({"intent": "unused", "agents": ["classification"]})

    update = run_orchestrator_agent(state, model=model)

    assert model.calls == 0
    assert update["next_agent"] == "finish"
    assert update["execution_step"] == state["max_steps"]


def test_orchestrator_enforces_completeness_and_research_prerequisites() -> None:
    update = run_orchestrator_agent(
        create_initial_state("Use the EPA handbook to calculate completeness for 18 valid samples out of 24 planned samples."),
        model=FakeRoutingModel({"intent": "summary", "agents": []}),
    )

    assert update["requested_route"] == []
    assert update["sample_counts"] == {"valid": 18, "planned": 24}
    assert update["requested_agents"] == [
        "environmental_research",
        "classification",
        "evidence_review",
        "report",
    ]


def test_orchestrator_keeps_unrelated_requests_conditional_and_rejects_invalid_counts() -> None:
    unrelated = run_orchestrator_agent(
        create_initial_state("Classify this water observation"),
        model=FakeRoutingModel({"intent": "classification", "agents": ["classification"]}),
    )
    invalid = run_orchestrator_agent(
        create_initial_state("Calculate completeness for 8 valid samples out of 0 planned samples."),
        model=FakeRoutingModel({"intent": "completeness", "agents": []}),
    )
    missing = run_orchestrator_agent(
        create_initial_state("Calculate completeness for this observation."),
        model=FakeRoutingModel({"intent": "completeness", "agents": []}),
    )

    assert unrelated["requested_agents"] == ["classification", "report"]
    assert invalid["sample_counts"] is None
    assert invalid["routing_error_category"] == "invalid_sample_counts"
    assert missing["sample_counts"] is None
    assert missing["routing_error_category"] == "missing_sample_counts"
    assert missing["requested_agents"] == ["report"]


def test_orchestrator_preserves_routing_and_sample_count_diagnostics_together() -> None:
    update = run_orchestrator_agent(
        create_initial_state("Calculate completeness for 8 valid samples out of 0 planned samples."),
        model=FakeRoutingModel({"agents": "not-a-list"}),
    )

    assert "Invalid routing output" in update["uncertainty"]["reason"]
    assert "Sample-count validation failed: invalid_sample_counts" in update["uncertainty"]["reason"]
    assert update["routing_error_categories"] == [
        "invalid_routing_output",
        "invalid_sample_counts",
    ]
