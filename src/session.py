"""Process-local session interface for checkpoint-backed EcoTrace requests."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from src.review import ReviewDecision, validate_review_decision, validate_revision_feedback
from src.state import EcoTraceState, create_initial_state


THREAD_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


def validate_thread_id(thread_id: str) -> str:
    """Validate an explicit, portable checkpoint namespace identifier."""

    if not isinstance(thread_id, str) or not THREAD_ID_PATTERN.fullmatch(thread_id):
        raise ValueError("thread_id must use 1-64 letters, digits, underscores, or hyphens")
    return thread_id


class EcoTraceSession:
    """Reuse a checkpointed graph while isolating explicit threads.

    LangGraph ``InMemorySaver`` is process-local only and is not durable storage.
    """

    def __init__(self, graph: Any) -> None:
        self._graph = graph

    @staticmethod
    def _config(thread_id: str) -> dict[str, dict[str, str]]:
        return {"configurable": {"thread_id": thread_id}}

    def _has_pending_review(self, thread_id: str) -> bool:
        snapshot = self._graph.get_state(self._config(thread_id))
        has_interrupt = any(
            getattr(task, "interrupts", ())
            for task in getattr(snapshot, "tasks", ())
        )
        return has_interrupt or "human_review" in getattr(snapshot, "next", ())

    def _known_thread(self, thread_id: str) -> bool:
        snapshot = self._graph.get_state(self._config(thread_id))
        return bool(getattr(snapshot, "values", {}))

    def _pending_review_payload(self, thread_id: str) -> dict[str, Any]:
        snapshot = self._graph.get_state(self._config(thread_id))
        for task in getattr(snapshot, "tasks", ()):
            for pending_interrupt in getattr(task, "interrupts", ()):
                payload = getattr(pending_interrupt, "value", None)
                if isinstance(payload, dict) and isinstance(payload.get("review_id"), str):
                    return payload
        raise ValueError("thread has no pending human review")

    def submit(
        self,
        request: str,
        *,
        thread_id: str,
        image_reference: str | None = None,
        max_steps: int = 12,
    ) -> EcoTraceState:
        """Submit one clean request turn, preserving only reducer-managed messages."""

        validated_thread_id = validate_thread_id(thread_id)
        if self._has_pending_review(validated_thread_id):
            raise ValueError("thread has a pending human review")
        if not isinstance(request, str) or not request.strip():
            raise ValueError("request must be a non-empty string")
        state = create_initial_state(
            user_request=request.strip(), image_reference=image_reference, max_steps=max_steps
        )
        state["messages"] = [HumanMessage(content=state["user_request"])]
        return self._graph.invoke(state, self._config(validated_thread_id))

    def resume_review(
        self,
        decision: ReviewDecision,
        *,
        thread_id: str,
        feedback: str | None = None,
        review_id: str | None = None,
    ) -> EcoTraceState:
        """Resume a pending review using the same explicit checkpoint thread."""

        validated_thread_id = validate_thread_id(thread_id)
        validated_decision = validate_review_decision(decision)
        if not self._known_thread(validated_thread_id):
            raise ValueError("unknown thread_id")
        if not self._has_pending_review(validated_thread_id):
            raise ValueError("thread has no pending human review")
        payload = self._pending_review_payload(validated_thread_id)
        expected_review_id = payload["review_id"]
        if review_id is not None and review_id != expected_review_id:
            raise ValueError("review_id does not match the current pending draft")
        validated_feedback = (
            validate_revision_feedback(feedback) if validated_decision == "revise" else None
        )
        return self._graph.invoke(
            Command(
                resume={
                    "decision": validated_decision,
                    "feedback": validated_feedback,
                    "review_id": expected_review_id,
                }
            ),
            self._config(validated_thread_id),
        )
