"""Offline checkpoint-memory and thread-isolation tests."""

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from src.graph import GraphDependencies, build_graph
from src.session import EcoTraceSession, validate_thread_id
from src.state import create_initial_state


class RecordingModel:
    def __init__(self, responses: dict[str, Any]) -> None:
        self.responses = responses
        self.prompts: list[str] = []
        self.schema_name = ""

    def with_structured_output(self, schema: type[Any]) -> "RecordingModel":
        self.schema_name = schema.__name__
        return self

    def invoke(self, prompt: str) -> Any:
        self.prompts.append(prompt)
        return self.responses[self.schema_name]


class FakeTool:
    def invoke(self, _: dict[str, Any]) -> dict[str, Any]:
        return {"status": "ok", "evidence": []}


def _session() -> tuple[EcoTraceSession, RecordingModel]:
    orchestrator = RecordingModel({"RoutingDecision": {"intent": "report", "agents": []}})
    dependencies = GraphDependencies(
        orchestrator_model=orchestrator,
        research_model=RecordingModel({"ResearchOutput": {"summary": "unused"}}),
        classification_model=RecordingModel(
            {"ClassificationOutput": {"category": "unused", "rationale": "unused"}}
        ),
        evidence_review_model=RecordingModel({"EvidenceReviewOutput": {"assessment": "unused"}}),
        report_model=RecordingModel(
            {
                "ReportOutput": {
                    "evidence_summary": "No current-turn evidence.",
                    "interpretation": "A draft only.",
                    "limitations": "Not certification.",
                }
            }
        ),
        vision_model=RecordingModel({"VisionOutput": {"observation": "unused"}}),
        retrieval_tool=FakeTool(),
        completeness_tool=FakeTool(),
    )
    return EcoTraceSession(build_graph(dependencies, checkpointer=InMemorySaver())), orchestrator


def test_same_thread_preserves_messages_uses_bounded_history_and_resets_turn_state() -> None:
    session, orchestrator = _session()
    first = session.submit(
        "Calculate completeness for 3 valid samples out of 4 planned samples.", thread_id="alpha"
    )
    second = session.submit("What did I ask before?", thread_id="alpha")

    assert first["sample_counts"] == {"valid": 3, "planned": 4}
    assert second["sample_counts"] is None
    assert second["approval_status"] == "pending"
    assert second["retrieved_evidence"] == []
    assert second["environmental_classification"] is None
    assert second["agent_trace"] == [
        {"agent": "orchestrator", "status": "completed"},
        {"agent": "report", "status": "completed"},
    ]
    assert [message.type for message in second["messages"]] == ["human", "ai", "human", "ai"]
    assert "3 valid samples out of 4" in orchestrator.prompts[-1]
    assert len(orchestrator.prompts[-1]) < 3_500


def test_threads_are_isolated_and_invalid_ids_are_rejected() -> None:
    session, orchestrator = _session()
    session.submit("Thread alpha history.", thread_id="alpha")
    beta = session.submit("Thread beta request.", thread_id="beta")

    assert [message.content for message in beta["messages"] if message.type == "human"] == [
        "Thread beta request."
    ]
    assert "Thread alpha history." not in orchestrator.prompts[-1]
    for invalid in ("", "has space", "slash/id", "x" * 65):
        with pytest.raises(ValueError):
            validate_thread_id(invalid)


def test_stateless_graph_remains_usable_without_a_checkpointer() -> None:
    dependencies = GraphDependencies(
        orchestrator_model=RecordingModel({"RoutingDecision": {"intent": "report", "agents": []}}),
        research_model=RecordingModel({"ResearchOutput": {"summary": "unused"}}),
        classification_model=RecordingModel({"ClassificationOutput": {"category": "unused", "rationale": "unused"}}),
        evidence_review_model=RecordingModel({"EvidenceReviewOutput": {"assessment": "unused"}}),
        report_model=RecordingModel({"ReportOutput": {"evidence_summary": "e", "interpretation": "i", "limitations": "l"}}),
        vision_model=RecordingModel({"VisionOutput": {"observation": "unused"}}),
        retrieval_tool=FakeTool(),
        completeness_tool=FakeTool(),
    )
    result = build_graph(dependencies).invoke(create_initial_state("Stateless"))
    assert result["draft_report"] is not None
