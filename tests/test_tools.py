from __future__ import annotations

import pytest
from langchain_core.tools import BaseTool

from src.knowledge_base import RetrievalResult
from src.tools import MAX_TOP_K, calculate_completeness, create_retrieval_tool


class FakeKnowledgeBase:
    def __init__(self, results: list[RetrievalResult]) -> None:
        self.results = results
        self.calls: list[tuple[str, int]] = []

    def retrieve(self, query: str, *, top_k: int) -> list[RetrievalResult]:
        self.calls.append((query, top_k))
        return self.results


def test_retrieval_tool_invocation_preserves_metadata() -> None:
    result = RetrievalResult(
        text="Handbook text",
        metadata={
            "document_id": "EPA-206-B-18-001",
            "source": "data/citizen_science_handbook.pdf",
            "pdf_page": 4,
            "printed_page": 3,
            "chunk_id": "chunk-4-1",
        },
        distance=0.125,
    )
    knowledge_base = FakeKnowledgeBase([result])
    retrieval_tool = create_retrieval_tool(knowledge_base)

    assert isinstance(retrieval_tool, BaseTool)
    assert retrieval_tool.name == "retrieve_epa_evidence"
    response = retrieval_tool.invoke({"query": " quality assurance ", "top_k": 2})
    assert knowledge_base.calls == [("quality assurance", 2)]
    assert response["status"] == "ok"
    assert response["evidence"] == [{"text": "Handbook text", **result.metadata, "distance": 0.125}]
    assert "not a confidence" in response["note"]


def test_retrieval_tool_handles_empty_results_and_top_k_boundaries() -> None:
    knowledge_base = FakeKnowledgeBase([])
    retrieval_tool = create_retrieval_tool(knowledge_base)

    response = retrieval_tool.invoke({"query": "monitoring"})
    assert response == {
        "status": "no_results",
        "evidence": [],
        "message": "No matching EPA handbook evidence was retrieved.",
    }
    retrieval_tool.invoke({"query": "monitoring", "top_k": MAX_TOP_K})
    assert knowledge_base.calls == [("monitoring", 4), ("monitoring", MAX_TOP_K)]
    for invalid_top_k in (0, MAX_TOP_K + 1, True, "4"):
        with pytest.raises(ValueError):
            retrieval_tool.invoke({"query": "monitoring", "top_k": invalid_top_k})


def test_retrieval_tool_rejects_invalid_dependencies_and_queries() -> None:
    with pytest.raises(ValueError, match="knowledge_base"):
        create_retrieval_tool(None)
    retrieval_tool = create_retrieval_tool(FakeKnowledgeBase([]))
    for query in ("", "   ", None):
        with pytest.raises(ValueError):
            retrieval_tool.invoke({"query": query})


def test_calculate_completeness_tool_invocation_and_validation() -> None:
    assert isinstance(calculate_completeness, BaseTool)
    assert calculate_completeness.name == "calculate_completeness"
    assert calculate_completeness.invoke({"valid": 1, "planned": 3}) == {
        "valid": 1,
        "planned": 3,
        "completeness_percent": 33.33,
    }
    assert calculate_completeness.invoke({"valid": 4, "planned": 4})["completeness_percent"] == 100.0
    for valid, planned in ((-1, 4), (1, -4), (1, 0), (5, 4), (True, 4), (1.0, 4)):
        with pytest.raises(ValueError):
            calculate_completeness.invoke({"valid": valid, "planned": planned})
