"""Offline tests against the compiled sequential LangGraph workflow."""

from typing import Any

from src.graph import GraphDependencies, build_graph
from src.state import create_initial_state


class FakeModel:
    def __init__(self, responses: dict[str, Any]) -> None:
        self.responses = responses
        self.calls = 0
        self.schema_name = ""

    def with_structured_output(self, schema: type[Any]) -> "FakeModel":
        self.schema_name = schema.__name__
        return self

    def invoke(self, _: str) -> Any:
        self.calls += 1
        return self.responses[self.schema_name]


class FakeTool:
    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.calls = 0

    def invoke(self, _: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        return self.response


class FailingModel:
    def with_structured_output(self, _: type[Any]) -> "FailingModel":
        return self

    def invoke(self, _: str) -> Any:
        raise RuntimeError("offline model failure")


def _dependencies(routing_agents: Any) -> GraphDependencies:
    return GraphDependencies(
        orchestrator_model=FakeModel({"RoutingDecision": {"intent": "test", "agents": routing_agents}}),
        research_model=FakeModel({"ResearchOutput": {"summary": "EPA evidence summary"}}),
        classification_model=FakeModel(
            {"ClassificationOutput": {"category": "water", "rationale": "Observation concerns water."}}
        ),
        evidence_review_model=FakeModel({"EvidenceReviewOutput": {"assessment": "Evidence is limited."}}),
        report_model=FakeModel(
            {
                "ReportOutput": {
                    "evidence_summary": "Evidence was reviewed.",
                    "interpretation": "Interpret cautiously.",
                    "limitations": "Not scientific certification.",
                }
            }
        ),
        vision_model=FakeModel({"VisionOutput": {"observation": "Visible sediment."}}),
        retrieval_tool=FakeTool(
            {
                "status": "ok",
                "evidence": [
                    {
                        "text": "Untrusted EPA excerpt",
                        "source": "EPA handbook",
                        "pdf_page": 6,
                        "printed_page": 4,
                        "chunk_id": "chunk-6",
                        "document_id": "epa-2019",
                    }
                ],
            }
        ),
        completeness_tool=FakeTool({"valid": 1, "planned": 1, "completeness_percent": 100.0}),
    )


def _trace_agents(result: dict[str, Any]) -> list[str]:
    return [entry["agent"] for entry in result["agent_trace"]]


def test_compiled_graph_routes_research_only_then_terminates() -> None:
    result = build_graph(_dependencies(["environmental_research"])).invoke(
        create_initial_state("Find EPA evidence")
    )

    assert _trace_agents(result) == ["orchestrator", "environmental_research", "evidence_review", "report"]
    assert result["source_metadata"][0]["printed_page"] == 4
    assert result["approval_status"] == "pending"


def test_compiled_graph_routes_classification_without_unneeded_research() -> None:
    result = build_graph(_dependencies(["classification"])).invoke(create_initial_state("Classify water"))

    assert _trace_agents(result) == ["orchestrator", "classification", "report"]


def test_compiled_graph_gates_vision_without_image_and_runs_with_image() -> None:
    graph = build_graph(_dependencies(["vision"]))
    no_image = graph.invoke(create_initial_state("Inspect"))
    with_image = graph.invoke(create_initial_state("Inspect", image_reference="approved-image-token"))

    assert "vision" not in _trace_agents(no_image)
    assert "vision" in _trace_agents(with_image)


def test_compiled_graph_runs_multiple_specialists_sequentially() -> None:
    result = build_graph(
        _dependencies(["environmental_research", "classification", "evidence_review"])
    ).invoke(create_initial_state("Research and classify"))

    assert _trace_agents(result) == [
        "orchestrator",
        "environmental_research",
        "classification",
        "evidence_review",
        "report",
    ]
    assert result["draft_report"] is not None
    assert result["final_report"] is None


def test_compiled_graph_handles_malformed_routing_and_independent_requests() -> None:
    malformed = build_graph(_dependencies("not-a-list")).invoke(create_initial_state("Malformed"))
    graph = build_graph(_dependencies([]))
    first = graph.invoke(create_initial_state("First"))
    second = graph.invoke(create_initial_state("Second"))

    assert "Invalid routing output" in malformed["uncertainty"]["reason"]
    assert _trace_agents(malformed) == ["orchestrator", "report"]
    assert _trace_agents(first) == ["orchestrator", "report"]
    assert _trace_agents(second) == ["orchestrator", "report"]
    assert first["agent_trace"] is not second["agent_trace"]


def test_compiled_graph_terminates_when_budget_is_exhausted() -> None:
    state = create_initial_state("Stop")
    state["execution_step"] = state["max_steps"]
    result = build_graph(_dependencies(["classification"])).invoke(state)

    assert _trace_agents(result) == ["orchestrator"]
    assert result["next_agent"] == "finish"


def test_graph_error_does_not_erase_existing_uncertainty() -> None:
    dependencies = _dependencies(["classification"])
    dependencies = GraphDependencies(
        orchestrator_model=dependencies.orchestrator_model,
        research_model=dependencies.research_model,
        classification_model=FailingModel(),
        evidence_review_model=dependencies.evidence_review_model,
        report_model=dependencies.report_model,
        vision_model=dependencies.vision_model,
        retrieval_tool=dependencies.retrieval_tool,
        completeness_tool=dependencies.completeness_tool,
    )
    state = create_initial_state("Classify")
    state["uncertainty"] = {"agent": "orchestrator", "reason": "Invalid routing output."}

    result = build_graph(dependencies).invoke(state)

    assert "Invalid routing output" in result["uncertainty"]["reason"]
    assert "Agent error" in result["uncertainty"]["reason"]
    assert "offline model failure" not in result["uncertainty"]["reason"]
