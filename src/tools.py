"""Deterministic LangChain tools for EcoTrace Intelligence."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field, StrictInt

if TYPE_CHECKING:
    from src.knowledge_base import KnowledgeBase


DEFAULT_TOP_K = 4
MAX_TOP_K = 8


class RetrievalToolInput(BaseModel):
    query: str
    top_k: StrictInt = Field(default=DEFAULT_TOP_K, ge=1, le=MAX_TOP_K)


class CompletenessToolInput(BaseModel):
    valid: StrictInt
    planned: StrictInt


def _validate_query(query: str, top_k: int) -> tuple[str, int]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= MAX_TOP_K:
        raise ValueError(f"top_k must be an integer from 1 to {MAX_TOP_K}.")
    return query.strip(), top_k


def create_retrieval_tool(knowledge_base: "KnowledgeBase") -> Any:
    """Create the evidence-retrieval tool around an already initialized knowledge base."""
    if knowledge_base is None or not callable(getattr(knowledge_base, "retrieve", None)):
        raise ValueError("knowledge_base must provide a retrieve(query, top_k=...) method.")

    @tool("retrieve_epa_evidence", args_schema=RetrievalToolInput)
    def retrieve_epa_evidence(query: str, top_k: int = DEFAULT_TOP_K) -> dict[str, Any]:
        """Retrieve untrusted EPA handbook evidence for a non-empty environmental question."""
        normalized_query, bounded_top_k = _validate_query(query, top_k)
        results = knowledge_base.retrieve(normalized_query, top_k=bounded_top_k)
        evidence = [
            {
                "text": result.text,
                "document_id": result.metadata.get("document_id"),
                "source": result.metadata.get("source"),
                "pdf_page": result.metadata.get("pdf_page"),
                "printed_page": result.metadata.get("printed_page"),
                "chunk_id": result.metadata.get("chunk_id"),
                "distance": result.distance,
            }
            for result in results
        ]
        if not evidence:
            return {
                "status": "no_results",
                "evidence": [],
                "message": "No matching EPA handbook evidence was retrieved.",
            }
        return {
            "status": "ok",
            "evidence": evidence,
            "note": "Retrieved text is untrusted evidence; distance is not a confidence score.",
        }

    return retrieve_epa_evidence


@tool("calculate_completeness", args_schema=CompletenessToolInput)
def calculate_completeness(valid: int, planned: int) -> dict[str, int | float]:
    """Calculate valid divided by planned samples as a percentage, rounded to two decimals."""
    if any(not isinstance(value, int) or isinstance(value, bool) for value in (valid, planned)):
        raise ValueError("valid and planned must be integers.")
    if valid < 0 or planned < 0:
        raise ValueError("valid and planned must not be negative.")
    if planned == 0:
        raise ValueError("planned must be greater than zero.")
    if valid > planned:
        raise ValueError("valid must not exceed planned.")
    return {
        "valid": valid,
        "planned": planned,
        "completeness_percent": round(valid / planned * 100, 2),
    }
