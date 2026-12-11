"""Explicit end-to-end smoke runner for the EPA completeness scenario.

Run this module directly only after selecting offline or live mode. Offline mode
uses deterministic structured-output fakes; live mode is an explicit opt-in.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from src.graph import GraphDependencies, build_graph
from src.knowledge_base import build_or_load_knowledge_base
from src.llm import create_chat_model, load_llm_config
from src.tools import calculate_completeness, create_retrieval_tool
from src.state import create_initial_state


MAX_MODEL_INVOCATIONS = 5
SCENARIO_REQUEST = (
    "Use the EPA handbook to assess documentation needs for 18 valid samples out of "
    "24 planned samples, calculate completeness, and provide a cautious report."
)


class ModelBudgetExceeded(RuntimeError):
    """Raised before an outbound model invocation exceeds the smoke-test budget."""


class InvocationLimitedModel:
    """Wrap a structured-output model and count calls without exposing configuration."""

    def __init__(self, model: Any, maximum: int = MAX_MODEL_INVOCATIONS) -> None:
        self._model = model
        self._maximum = maximum
        self.invocations = 0
        self.token_usage: dict[str, int] | None = None

    def with_structured_output(self, schema: type[Any]) -> "InvocationLimitedModel":
        self._structured_model = self._model.with_structured_output(schema)
        return self

    def invoke(self, prompt: str) -> Any:
        if self.invocations >= self._maximum:
            raise ModelBudgetExceeded("Smoke model invocation budget exhausted.")
        self.invocations += 1
        response = self._structured_model.invoke(prompt)
        usage = getattr(response, "usage_metadata", None)
        if isinstance(usage, dict):
            numeric_usage = {key: value for key, value in usage.items() if isinstance(value, int)}
            if numeric_usage:
                self.token_usage = numeric_usage
        return response


class OfflineScenarioModel:
    """Deterministic structured outputs for the representative offline scenario."""

    def __init__(self) -> None:
        self.invocations = 0
        self._schema_name = ""

    def with_structured_output(self, schema: type[Any]) -> "OfflineScenarioModel":
        self._schema_name = schema.__name__
        return self

    def invoke(self, _: str) -> dict[str, Any]:
        self.invocations += 1
        outputs = {
            "RoutingDecision": {
                "intent": "EPA completeness assessment",
                "agents": ["environmental_research", "classification", "evidence_review"],
            },
            "ResearchOutput": {"summary": "EPA evidence was retrieved.", "uncertainty": None},
            "ClassificationOutput": {
                "category": "environmental data completeness",
                "rationale": "The request provides valid and planned sample counts.",
                "valid": 18,
                "planned": 24,
                "uncertainty": None,
            },
            "EvidenceReviewOutput": {"assessment": "Evidence is source-linked.", "uncertainty": None},
            "ReportOutput": {
                "evidence_summary": "Retrieved EPA handbook evidence was considered.",
                "interpretation": "The completeness calculation supports a cautious interpretation.",
                "limitations": "This is decision support, not scientific or regulatory certification.",
            },
        }
        return outputs[self._schema_name]


@dataclass(frozen=True)
class SmokeResult:
    """Concise, non-sensitive smoke-run result."""

    mode: str
    passed: bool
    assertions: dict[str, bool]
    model_invocations: int
    token_usage: dict[str, int] | None
    requested_route: list[str]
    effective_route: list[str]
    agent_trace: list[dict[str, Any]]
    completeness_result: dict[str, Any] | None
    error_categories: list[str]
    failed_assertions: list[str]


def _make_live_model() -> InvocationLimitedModel:
    """Create the explicit opt-in live model with retries disabled for this run."""

    config = replace(load_llm_config(), max_retries=0)
    return InvocationLimitedModel(create_chat_model(config))


def run_smoke(
    *,
    pdf_path: str | Path,
    index_path: str | Path,
    live: bool = False,
    knowledge_base: Any | None = None,
) -> SmokeResult:
    """Run the representative completeness scenario and return acceptance evidence.

    In normal execution, explicit PDF and index paths create or reuse the native
    Chroma index. Tests may inject a retrieval-compatible knowledge base.
    """

    resolved_knowledge_base = knowledge_base
    if resolved_knowledge_base is None:
        resolved_knowledge_base = build_or_load_knowledge_base(
            pdf_path, persist_directory=index_path
        ).knowledge_base
    retrieval_tool = create_retrieval_tool(resolved_knowledge_base)
    model: Any = _make_live_model() if live else OfflineScenarioModel()
    dependencies = GraphDependencies(
        orchestrator_model=model,
        research_model=model,
        classification_model=model,
        evidence_review_model=model,
        report_model=model,
        vision_model=model,
        retrieval_tool=retrieval_tool,
        completeness_tool=calculate_completeness,
    )
    state = create_initial_state(SCENARIO_REQUEST, max_steps=MAX_MODEL_INVOCATIONS)
    result = build_graph(dependencies).invoke(state)
    trace = list(result["agent_trace"])
    trace_agents = [entry.get("agent") for entry in trace]
    metadata = result.get("source_metadata", [])
    completeness = result.get("completeness_result")
    assertions = {
        "routing": trace_agents == [
            "orchestrator",
            "environmental_research",
            "classification",
            "evidence_review",
            "report",
        ],
        "evidence": bool(result.get("retrieved_evidence")),
        "source_metadata": bool(metadata)
        and all("pdf_page" in item and "printed_page" in item for item in metadata),
        "completeness": completeness == {
            "valid": 18,
            "planned": 24,
            "completeness_percent": 75.0,
        },
        "draft_report": bool(result.get("draft_report")),
        "bounded_execution": result.get("execution_step", 0) <= state["max_steps"]
        and len(trace) <= state["max_steps"],
        "vision_skipped": "vision" not in trace_agents,
        "unapproved": result.get("final_report") is None
        and result.get("approval_status") != "approved",
        "model_budget": model.invocations <= MAX_MODEL_INVOCATIONS,
    }
    error_categories = [
        category
        for category in result.get("routing_error_categories", [])
        if isinstance(category, str)
    ]
    if any(entry.get("status") == "error" for entry in trace):
        error_categories.append("agent_error")
    if any(entry.get("status") == "uncertain" for entry in trace):
        error_categories.append("agent_uncertainty")
    token_usage = getattr(model, "token_usage", None)
    return SmokeResult(
        mode="live" if live else "offline",
        passed=all(assertions.values()),
        assertions=assertions,
        model_invocations=model.invocations,
        token_usage=token_usage,
        requested_route=list(result.get("requested_route", [])),
        effective_route=list(result.get("requested_agents", [])),
        agent_trace=trace,
        completeness_result=completeness,
        error_categories=error_categories,
        failed_assertions=[name for name, passed in assertions.items() if not passed],
    )


def format_smoke_result(result: SmokeResult) -> str:
    """Render only concise acceptance information, never configuration or credentials."""

    status = "PASS" if result.passed else "FAIL"
    usage = result.token_usage if result.token_usage is not None else "unavailable"
    return (
        f"Smoke {status} ({result.mode}); model invocations: {result.model_invocations}; "
        f"token usage: {usage}; requested route: {result.requested_route}; "
        f"effective route: {result.effective_route}; trace: {result.agent_trace}; "
        f"completeness: {result.completeness_result}; errors: {result.error_categories}; "
        f"failed assertions: {result.failed_assertions}"
    )


def _parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the EcoTrace completeness smoke scenario.")
    parser.add_argument("--pdf-path", required=True)
    parser.add_argument("--index-path", required=True)
    parser.add_argument("--live", action="store_true", help="Explicitly permit OpenRouter model calls.")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = _parse_arguments()
    try:
        print(
            format_smoke_result(
                run_smoke(
                    pdf_path=arguments.pdf_path,
                    index_path=arguments.index_path,
                    live=arguments.live,
                )
            )
        )
    except Exception:
        print("Smoke FAIL; execution did not complete safely.")
