"""Serializable human-review payloads and decision validation."""

from __future__ import annotations

import hashlib
from typing import Any, Literal

from src.state import EcoTraceState


ReviewDecision = Literal["approve", "reject", "revise"]
MAX_REVISION_FEEDBACK_CHARACTERS = 1_000


def validate_review_decision(value: Any) -> ReviewDecision:
    """Accept only an explicit human approval, rejection, or revision request."""

    if value not in ("approve", "reject", "revise") or not isinstance(value, str):
        raise ValueError("review decision must be 'approve', 'reject', or 'revise'")
    return value


def validate_revision_feedback(value: Any) -> str:
    """Accept concise human feedback only; it remains untrusted prompt content."""

    if not isinstance(value, str) or not value.strip():
        raise ValueError("revision feedback must be a non-empty string")
    feedback = value.strip()
    if len(feedback) > MAX_REVISION_FEEDBACK_CHARACTERS:
        raise ValueError(f"revision feedback must be at most {MAX_REVISION_FEEDBACK_CHARACTERS} characters")
    return feedback


def review_identity(state: EcoTraceState) -> str:
    """Identify the exact current draft without storing secrets or runtime objects."""

    draft = str(state.get("draft_report", ""))
    revision_count = int(state.get("revision_count", 0))
    digest = hashlib.sha256(draft.encode("utf-8")).hexdigest()[:16]
    return f"r{revision_count}-{digest}"


def validate_review_resume(value: Any, expected_review_id: str) -> tuple[ReviewDecision, str | None]:
    """Validate a resume value against the interrupt's current draft identity."""

    if not isinstance(value, dict) or value.get("review_id") != expected_review_id:
        raise ValueError("review resume does not match the current pending draft")
    decision = validate_review_decision(value.get("decision"))
    feedback = validate_revision_feedback(value.get("feedback")) if decision == "revise" else None
    return decision, feedback


def create_review_payload(state: EcoTraceState) -> dict[str, Any]:
    """Build serializable review data from current-turn state only."""

    return {
        "review_id": review_identity(state),
        "draft_report": state.get("draft_report"),
        "source_references": list(state.get("source_metadata", [])),
        "uncertainty": state.get("uncertainty"),
        "supported_decisions": ["approve", "reject", "revise"],
        "revision_count": int(state.get("revision_count", 0)),
        "max_revisions": int(state.get("max_revisions", 2)),
    }
