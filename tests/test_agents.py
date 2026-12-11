"""Offline tests for specialist-agent partial state updates."""

from copy import deepcopy
from typing import Any

from src.agents import (
    run_classification_agent,
    run_evidence_review_agent,
    run_report_agent,
    run_research_agent,
    run_vision_agent,
)
from src.state import create_initial_state
from src.tools import calculate_completeness


class FakeStructuredModel:
    def __init__(self, response: Any) -> None:
        self.response = response
        self.calls = 0
        self.schema: type[Any] | None = None

    def with_structured_output(self, schema: type[Any]) -> "FakeStructuredModel":
        self.schema = schema
        return self

    def invoke(self, _: str) -> Any:
        self.calls += 1
        return self.response


class FakeTool:
    def __init__(self, response: dict[str, Any]) -> None:
        self.response = response
        self.calls: list[dict[str, Any]] = []

    def invoke(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(payload)
        return self.response


def test_research_agent_preserves_metadata_and_does_not_mutate_state() -> None:
    state = create_initial_state("How should observations be documented?")
    before = deepcopy(state)
    model = FakeStructuredModel({"summary": "Documentation should be recorded.", "uncertainty": None})
    retrieval = FakeTool(
        {
            "status": "ok",
            "evidence": [
                {
                    "text": "Untrusted handbook excerpt",
                    "source": "EPA handbook",
                    "pdf_page": 6,
                    "printed_page": 4,
                    "chunk_id": "chunk-6",
                    "document_id": "epa-2019",
                }
            ],
        }
    )

    update = run_research_agent(state, model=model, retrieval_tool=retrieval)

    assert state == before
    assert retrieval.calls == [{"query": state["user_request"], "top_k": 4}]
    assert update["source_metadata"][0]["printed_page"] == 4
    assert update["retrieved_evidence"][0]["text"] == "Untrusted handbook excerpt"


def test_research_agent_handles_missing_evidence_without_calling_model() -> None:
    state = create_initial_state("Find evidence")
    model = FakeStructuredModel({"summary": "unused"})
    update = run_research_agent(
        state,
        model=model,
        retrieval_tool=FakeTool({"status": "no_results", "evidence": []}),
    )

    assert model.calls == 0
    assert "No EPA evidence" in update["uncertainty"]["reason"]


def test_successful_research_does_not_erase_existing_routing_uncertainty() -> None:
    state = create_initial_state("Find evidence")
    state["uncertainty"] = {"agent": "orchestrator", "reason": "Invalid routing output."}
    update = run_research_agent(
        state,
        model=FakeStructuredModel({"summary": "Evidence was found."}),
        retrieval_tool=FakeTool(
            {
                "status": "ok",
                "evidence": [{"text": "Excerpt", "source": "EPA", "pdf_page": 2, "printed_page": 1}],
            }
        ),
    )

    assert "uncertainty" not in update


def test_classification_uses_completeness_tool_for_valid_counts() -> None:
    state = create_initial_state("Classify this water observation")
    state["sample_counts"] = {"valid": 3, "planned": 4}
    model = FakeStructuredModel(
        {"category": "water quality", "rationale": "The request concerns water."}
    )
    completeness = FakeTool({"valid": 3, "planned": 4, "completeness_percent": 75.0})

    update = run_classification_agent(state, model=model, completeness_tool=completeness)

    assert update["environmental_classification"]["category"] == "water quality"
    assert completeness.calls == [{"valid": 3, "planned": 4}]
    assert update["completeness_result"]["completeness_percent"] == 75.0


def test_classification_does_not_invent_missing_or_invalid_sample_counts() -> None:
    model = FakeStructuredModel({"category": "water quality", "rationale": "The request concerns water."})
    missing = run_classification_agent(
        create_initial_state("Calculate completeness"), model=model, completeness_tool=FakeTool({})
    )
    invalid_state = create_initial_state("Classify")
    invalid_state["sample_counts"] = {"valid": 4, "planned": 0}
    invalid = run_classification_agent(
        invalid_state, model=model, completeness_tool=calculate_completeness
    )

    assert "completeness_result" not in missing
    assert "completeness_result" not in invalid
    assert "Completeness unavailable" in invalid["uncertainty"]["reason"]


def test_malformed_structured_output_returns_uncertainty() -> None:
    update = run_classification_agent(
        create_initial_state("Classify"),
        model=FakeStructuredModel({"category": "water"}),
        completeness_tool=FakeTool({}),
    )

    assert "Structured output unavailable" in update["uncertainty"]["reason"]


def test_vision_requires_image_before_model_call() -> None:
    model = FakeStructuredModel({"observation": "unused"})
    update = run_vision_agent(create_initial_state("Inspect"), model=model)

    assert model.calls == 0
    assert "No image was supplied" in update["uncertainty"]["reason"]


def test_vision_uses_model_only_when_image_reference_exists() -> None:
    model = FakeStructuredModel({"observation": "Visible sediment", "uncertainty": "Image quality is limited."})
    update = run_vision_agent(
        create_initial_state("Inspect", image_reference="approved-image-token"), model=model
    )

    assert model.calls == 1
    assert update["environmental_classification"]["visual_observation"] == "Visible sediment"


def test_evidence_review_handles_missing_evidence() -> None:
    model = FakeStructuredModel({"assessment": "unused"})
    update = run_evidence_review_agent(create_initial_state("Review"), model=model)

    assert model.calls == 0
    assert "No retrieved evidence" in update["uncertainty"]["reason"]


def test_report_labels_evidence_calculations_interpretation_and_limitations() -> None:
    state = create_initial_state("Report")
    state["completeness_result"] = {"valid": 3, "planned": 4, "completeness_percent": 75.0}
    state["approval_status"] = "pending"
    update = run_report_agent(
        state,
        model=FakeStructuredModel(
            {
                "evidence_summary": "EPA evidence was reviewed.",
                "interpretation": "The observation merits follow-up.",
                "limitations": "No official certification is provided.",
            }
        ),
    )

    assert "Evidence" in update["final_report"]
    assert "Calculations" in update["final_report"]
    assert "Interpretation" in update["final_report"]
    assert "Limitations" in update["final_report"]
    assert "approval_status" not in update
