"""Offline acceptance tests for the explicit smoke runner."""

from src.live_smoke import (
    MAX_MODEL_INVOCATIONS,
    InvocationLimitedModel,
    format_smoke_result,
    run_smoke,
)


class FakeKnowledgeBase:
    def retrieve(self, _: str, *, top_k: int) -> list[object]:
        assert top_k == 4

        class Result:
            text = "EPA handbook excerpt about quality documentation."
            metadata = {
                "document_id": "epa-2019",
                "source": "EPA handbook",
                "pdf_page": 6,
                "printed_page": 4,
                "chunk_id": "chunk-6",
            }
            distance = 0.1

        return [Result()]


class FakeStructuredModel:
    def with_structured_output(self, _: type[object]) -> "FakeStructuredModel":
        return self

    def invoke(self, _: str) -> dict[str, str]:
        return {"response": "ok"}


def test_offline_smoke_meets_acceptance_assertions() -> None:
    result = run_smoke(
        pdf_path="unused.pdf",
        index_path="unused-index",
        knowledge_base=FakeKnowledgeBase(),
    )

    assert result.mode == "offline"
    assert result.passed
    assert result.assertions["completeness"]
    assert result.assertions["vision_skipped"]
    assert result.assertions["unapproved"]
    assert result.model_invocations == MAX_MODEL_INVOCATIONS
    assert result.token_usage is None
    assert result.requested_route == ["environmental_research", "classification", "evidence_review"]
    assert result.effective_route == [
        "environmental_research",
        "classification",
        "evidence_review",
        "report",
    ]
    assert result.failed_assertions == []


def test_smoke_result_format_does_not_include_sensitive_configuration() -> None:
    result = run_smoke(
        pdf_path="unused.pdf",
        index_path="unused-index",
        knowledge_base=FakeKnowledgeBase(),
    )

    rendered = format_smoke_result(result)

    assert "Smoke PASS" in rendered
    assert "model invocations: 5" in rendered
    assert "token usage: unavailable" in rendered
    assert "OPENROUTER" not in rendered


def test_invocation_limiter_stops_before_sixth_model_call() -> None:
    model = InvocationLimitedModel(FakeStructuredModel(), maximum=1)
    model.with_structured_output(object)
    model.invoke("first")

    try:
        model.invoke("second")
    except RuntimeError as error:
        assert "budget exhausted" in str(error)
    else:
        raise AssertionError("Expected the invocation limiter to stop the second call.")
