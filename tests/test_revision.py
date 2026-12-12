"""Offline LangGraph tests for bounded, human-guided report revisions."""

from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from src.graph import GraphDependencies, build_graph
from src.review import MAX_REVISION_FEEDBACK_CHARACTERS
from src.session import EcoTraceSession


class FakeModel:
    def __init__(self, responses: dict[str, list[dict[str, Any]]]) -> None:
        self.responses = responses
        self.calls = 0
        self.schema_name = ""

    def with_structured_output(self, schema: type[Any]) -> "FakeModel":
        self.schema_name = schema.__name__
        return self

    def invoke(self, _: str) -> dict[str, Any]:
        self.calls += 1
        return self.responses[self.schema_name].pop(0)


class FakeTool:
    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.calls = 0

    def invoke(self, _: dict[str, Any]) -> dict[str, Any]:
        self.calls += 1
        return self.response


def _session(report_outputs: list[dict[str, Any]]) -> tuple[EcoTraceSession, FakeModel, FakeTool, FakeTool]:
    orchestrator = FakeModel(
        {"RoutingDecision": [{"intent": "analysis", "agents": ["environmental_research", "classification"]}]}
    )
    report = FakeModel({"ReportOutput": report_outputs})
    retrieval = FakeTool(
        {
            "status": "ok",
            "evidence": [
                {
                    "text": "EPA excerpt",
                    "source": "EPA handbook",
                    "pdf_page": 6,
                    "printed_page": 4,
                    "chunk_id": "chunk-6",
                    "document_id": "epa-2019",
                }
            ],
        }
    )
    completeness = FakeTool({"valid": 3, "planned": 4, "completeness_percent": 75.0})
    dependencies = GraphDependencies(
        orchestrator_model=orchestrator,
        research_model=FakeModel({"ResearchOutput": [{"summary": "EPA evidence."}]}),
        classification_model=FakeModel(
            {"ClassificationOutput": [{"category": "water", "rationale": "Water observation."}]}
        ),
        evidence_review_model=FakeModel({"EvidenceReviewOutput": [{"assessment": "Supported."}]}),
        report_model=report,
        vision_model=FakeModel({"VisionOutput": [{"observation": "unused"}]}),
        retrieval_tool=retrieval,
        completeness_tool=completeness,
    )
    graph = build_graph(dependencies, checkpointer=InMemorySaver(), hitl_enabled=True)
    return EcoTraceSession(graph), report, retrieval, completeness


def _payload(result: dict[str, Any]) -> dict[str, Any]:
    return result["__interrupt__"][0].value


def _report(summary: str) -> dict[str, Any]:
    return {"evidence_summary": summary, "interpretation": "Cautious.", "limitations": "Draft."}


def test_revision_returns_to_review_and_requires_fresh_approval() -> None:
    session, report_model, retrieval, completeness = _session([_report("Initial."), _report("Revised.")])
    initial = _payload(
        session.submit(
            "Use EPA guidance for 3 valid samples out of 4 planned samples.", thread_id="revision"
        )
    )
    calls_before_revision = (retrieval.calls, completeness.calls)

    revised_result = session.resume_review(
        "revise", thread_id="revision", feedback="Clarify the limitations.", review_id=initial["review_id"]
    )
    revised = _payload(revised_result)

    assert revised["review_id"] != initial["review_id"]
    assert "Revised." in revised["draft_report"]
    assert revised_result["final_report"] is None
    assert revised_result["source_metadata"] == initial["source_references"]
    assert revised_result["completeness_result"]["completeness_percent"] == 75.0
    assert (retrieval.calls, completeness.calls) == calls_before_revision
    assert report_model.calls == 2

    approved = session.resume_review("approve", thread_id="revision", review_id=revised["review_id"])
    assert approved["final_report"] == revised["draft_report"]


def test_revision_validation_rejection_and_stale_identity_are_safe() -> None:
    session, _, _, _ = _session([_report("Initial."), _report("Revised.")])
    first = _payload(session.submit("EPA request.", thread_id="safe"))

    for feedback in (None, "", "x" * (MAX_REVISION_FEEDBACK_CHARACTERS + 1)):
        with pytest.raises(ValueError):
            session.resume_review("revise", thread_id="safe", feedback=feedback, review_id=first["review_id"])
    with pytest.raises(ValueError, match="decision"):
        session.resume_review("change", thread_id="safe", review_id=first["review_id"])  # type: ignore[arg-type]

    revised = _payload(
        session.resume_review("revise", thread_id="safe", feedback="Use plainer language.")
    )
    with pytest.raises(ValueError, match="review_id"):
        session.resume_review("approve", thread_id="safe", review_id=first["review_id"])
    rejected = session.resume_review("reject", thread_id="safe", review_id=revised["review_id"])
    assert rejected["final_report"] is None


def test_revision_limit_and_model_failure_keep_current_draft_reviewable() -> None:
    session, report_model, _, _ = _session([_report("Initial."), _report("First."), _report("Second.")])
    payload = _payload(session.submit("EPA request.", thread_id="limit"))
    for feedback in ("First change.", "Second change."):
        payload = _payload(session.resume_review("revise", thread_id="limit", feedback=feedback))
    before_limit = report_model.calls
    limited_result = session.resume_review("revise", thread_id="limit", feedback="Third change.")
    limited = _payload(limited_result)
    assert limited["revision_count"] == 2
    assert report_model.calls == before_limit
    assert limited_result["final_report"] is None
    assert session.resume_review("approve", thread_id="limit", review_id=limited["review_id"])["final_report"]

    failing, _, _, _ = _session([_report("Initial."), {"evidence_summary": "invalid"}])
    original = _payload(failing.submit("EPA request.", thread_id="failure"))
    failed_result = failing.resume_review("revise", thread_id="failure", feedback="Try again.")
    failed = _payload(failed_result)
    assert failed["draft_report"] == original["draft_report"]
    assert failed_result["final_report"] is None
    assert failing.resume_review("approve", thread_id="failure", review_id=failed["review_id"])["final_report"] == original["draft_report"]


def test_exhausted_execution_budget_does_not_call_revision_model() -> None:
    session, report_model, _, _ = _session([_report("Initial only.")])
    initial = _payload(session.submit("EPA request.", thread_id="budget", max_steps=5))

    budget_result = session.resume_review("revise", thread_id="budget", feedback="Revise this.")
    budget_payload = _payload(budget_result)

    assert report_model.calls == 1
    assert budget_payload["draft_report"] == initial["draft_report"]
    assert budget_result["final_report"] is None
    assert session.resume_review("approve", thread_id="budget", review_id=budget_payload["review_id"])["final_report"]
