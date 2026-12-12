"""Offline tests for real LangGraph report-review interruption and resumption."""

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from src.graph import GraphDependencies, build_graph
from src.session import EcoTraceSession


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
    def invoke(self, _: dict[str, Any]) -> dict[str, Any]:
        return {"status": "ok", "evidence": []}


def _session(*, report_response: dict[str, Any] | None = None) -> tuple[EcoTraceSession, FakeModel, FakeModel]:
    orchestrator = FakeModel({"RoutingDecision": {"intent": "report", "agents": []}})
    report = FakeModel(
        {
            "ReportOutput": report_response
            or {
                "evidence_summary": "Evidence summary.",
                "interpretation": "Interpret cautiously.",
                "limitations": "Not certification.",
            }
        }
    )
    dependencies = GraphDependencies(
        orchestrator_model=orchestrator,
        research_model=FakeModel({"ResearchOutput": {"summary": "unused"}}),
        classification_model=FakeModel(
            {"ClassificationOutput": {"category": "unused", "rationale": "unused"}}
        ),
        evidence_review_model=FakeModel({"EvidenceReviewOutput": {"assessment": "unused"}}),
        report_model=report,
        vision_model=FakeModel({"VisionOutput": {"observation": "unused"}}),
        retrieval_tool=FakeTool(),
        completeness_tool=FakeTool(),
    )
    graph = build_graph(dependencies, checkpointer=InMemorySaver(), hitl_enabled=True)
    return EcoTraceSession(graph), orchestrator, report


def _payload(interrupted: dict[str, Any]) -> dict[str, Any]:
    return interrupted["__interrupt__"][0].value


def test_graph_interrupts_after_draft_and_approval_finalizes_exact_draft() -> None:
    session, orchestrator, report = _session()
    interrupted = session.submit("Prepare a report.", thread_id="approve-thread")

    payload = _payload(interrupted)
    assert payload["draft_report"]
    assert payload["source_references"] == []
    assert payload["supported_decisions"] == ["approve", "reject", "revise"]
    assert interrupted["final_report"] is None
    calls_before_resume = (orchestrator.calls, report.calls)

    resumed = session.resume_review("approve", thread_id="approve-thread")

    assert resumed["approval_status"] == "approved"
    assert resumed["final_report"] == payload["draft_report"]
    assert (orchestrator.calls, report.calls) == calls_before_resume
    with pytest.raises(ValueError, match="no pending"):
        session.resume_review("approve", thread_id="approve-thread")


def test_rejection_terminates_without_a_final_report() -> None:
    session, _, _ = _session()
    session.submit("Prepare a report.", thread_id="reject-thread")

    resumed = session.resume_review("reject", thread_id="reject-thread")

    assert resumed["approval_status"] == "rejected"
    assert resumed["final_report"] is None


def test_session_validates_review_lifecycle_and_thread_isolation() -> None:
    session, _, _ = _session()
    session.submit("Alpha draft.", thread_id="alpha")
    beta_interrupt = session.submit("Beta draft.", thread_id="beta")

    with pytest.raises(ValueError, match="pending"):
        session.submit("Cannot replace alpha.", thread_id="alpha")
    with pytest.raises(ValueError, match="unknown"):
        session.resume_review("approve", thread_id="missing")
    with pytest.raises(ValueError, match="decision"):
        session.resume_review("approve now", thread_id="alpha")  # type: ignore[arg-type]

    session.resume_review("approve", thread_id="alpha")
    assert _payload(beta_interrupt)["draft_report"]
    beta_result = session.resume_review("reject", thread_id="beta")
    assert beta_result["approval_status"] == "rejected"
    next_interrupt = session.submit("A new alpha draft.", thread_id="alpha")
    assert next_interrupt["approval_status"] == "pending"
    assert next_interrupt["final_report"] is None
    assert _payload(next_interrupt)["draft_report"]


def test_missing_draft_cannot_be_approved() -> None:
    session, _, _ = _session(report_response={"evidence_summary": "missing fields"})
    result = session.submit("Broken report.", thread_id="broken")

    assert "__interrupt__" not in result
    assert result["approval_status"] == "rejected"
    assert result["final_report"] is None
    with pytest.raises(ValueError, match="no pending"):
        session.resume_review("approve", thread_id="broken")

