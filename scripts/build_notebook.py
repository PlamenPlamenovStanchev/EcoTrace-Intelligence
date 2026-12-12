"""Build the standalone EcoTrace implementation notebook from accepted modules.

This generator uses only the Python standard library.  It reads source without
executing it, validates every source and generated code cell with ``compile``,
and writes deterministic nbformat 4.5 JSON.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIRECTORY = ROOT / "src"
OUTPUT_PATH = ROOT / "notebooks" / "EcoTrace_Intelligence.ipynb"
MODULES = (
    "knowledge_base",
    "tools",
    "state",
    "llm",
    "agents",
    "orchestrator",
    "review",
    "graph",
    "session",
)


def _dependencies(module: str, source: str) -> set[str]:
    """Return dependencies among the selected ``src`` modules."""

    dependencies: set[str] = set()
    for node in ast.walk(ast.parse(source, filename=f"src/{module}.py")):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("src."):
            name = node.module.split(".", 1)[1].split(".", 1)[0]
            if name in MODULES and name != module:
                dependencies.add(name)
    return dependencies


def _ordered_sources() -> list[tuple[str, str]]:
    """Read, syntax-check, and topologically order the accepted modules."""

    sources: dict[str, str] = {}
    pending: dict[str, set[str]] = {}
    for module in MODULES:
        source = (SOURCE_DIRECTORY / f"{module}.py").read_text(encoding="utf-8")
        compile(source, f"src/{module}.py", "exec")
        sources[module] = source
        pending[module] = _dependencies(module, source)

    ordered: list[str] = []
    while pending:
        ready = sorted(name for name, requirements in pending.items() if not requirements)
        if not ready:
            raise RuntimeError(f"Cyclic selected-module imports: {sorted(pending)}")
        for name in ready:
            ordered.append(name)
            del pending[name]
        completed = set(ready)
        for requirements in pending.values():
            requirements.difference_update(completed)
    return [(module, sources[module]) for module in ordered]


def _cell(cell_type: str, source: str, cell_id: str) -> dict[str, object]:
    if cell_type == "code":
        compile(source, f"notebook:{cell_id}", "exec")
        return {
            "cell_type": "code",
            "execution_count": None,
            "id": cell_id,
            "metadata": {},
            "outputs": [],
            "source": source.splitlines(keepends=True),
        }
    return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": source.splitlines(keepends=True)}


def _bootstrap_cell() -> str:
    return '''# Synthetic in-notebook package used by the embedded production modules.
# It is created in memory; no repository checkout or local src directory is needed.
import sys
import types

_embedded_src = types.ModuleType("src")
_embedded_src.__path__ = []
sys.modules["src"] = _embedded_src

def _load_embedded_module(module_name: str, module_source: str) -> types.ModuleType:
    """Execute an accepted module under its original import name."""
    qualified_name = f"src.{module_name}"
    module = types.ModuleType(qualified_name)
    module.__package__ = "src"
    module.__file__ = f"<embedded {qualified_name}>"
    sys.modules[qualified_name] = module
    setattr(_embedded_src, module_name, module)
    exec(compile(module_source, module.__file__, "exec"), module.__dict__)
    return module
'''


def _module_cell(module: str, source: str) -> str:
    return (
        f"# Embedded accepted production module: src/{module}.py\n"
        f"_load_embedded_module({module!r}, {source!r})\n"
    )


def _demo_cell() -> str:
    """Return offline executable demonstrations using the embedded production APIs."""

    return '''# Offline fixture demonstrations: real graph/checkpoints, fake structured models only.
from dataclasses import dataclass
from src.graph import GraphDependencies, build_graph
from src.session import EcoTraceSession
from src.state import create_initial_state
from src.tools import create_retrieval_tool, calculate_completeness
from src.knowledge_base import RetrievalResult
from langgraph.checkpoint.memory import InMemorySaver

@dataclass
class FixtureKnowledgeBase:
    evidence: list
    def retrieve(self, query, *, top_k=4):
        return self.evidence[:top_k]

class FakeStructuredModel:
    def __init__(self, report_text="Initial draft"):
        self.schema_name = ""; self.prompts = []; self.report_text = report_text; self.calls = 0
    def with_structured_output(self, schema): self.schema_name = schema.__name__; return self
    def invoke(self, prompt):
        self.calls += 1; self.prompts.append(prompt)
        outputs = {
            "RoutingDecision": {"intent":"offline", "agents":["environmental_research","classification","vision"] if "image supplied: true" in prompt.lower() else ["environmental_research","classification"]},
            "ResearchOutput": {"summary":"Fixture EPA evidence."},
            "ClassificationOutput": {"category":"water quality", "rationale":"Fixture observation."},
            "VisionOutput": {"observation":"Fixture image observation."},
            "EvidenceReviewOutput": {"assessment":"Fixture evidence is limited."},
            "ReportOutput": {"evidence_summary":f"{self.report_text} call {self.calls}", "interpretation":"Cautious fixture interpretation.", "limitations":"Offline fixture; not certification."},
        }
        return outputs[self.schema_name]

FIXTURE = [RetrievalResult("Fixture EPA passage", {"document_id":"EPA-206-B-18-001", "source":"EPA handbook fixture", "pdf_page":6, "printed_page":4, "chunk_id":"fixture-p006-c001"}, 0.1)]
def offline_session(evidence=FIXTURE):
    models = [FakeStructuredModel(), FakeStructuredModel("Revised fixture draft")]
    retrieval = create_retrieval_tool(FixtureKnowledgeBase(evidence))
    dependencies = GraphDependencies(models[0], models[0], models[0], models[0], models[1], models[0], retrieval, calculate_completeness)
    return EcoTraceSession(build_graph(dependencies, checkpointer=InMemorySaver(), hitl_enabled=True)), models, retrieval

def payload(result): return result["__interrupt__"][0].value
def passed(name, assertion):
    assert assertion, name
    print(f"{name}: PASS")

results = []
# A/B: fixture evidence retains both page schemes; production tool computes 75.00.
s, models, tool = offline_session(); a = s.submit("Use EPA guidance for 18 valid samples out of 24 planned samples.", thread_id="a")
p = payload(a); passed("A", p["source_references"][0]["pdf_page"] == 6 and p["source_references"][0]["printed_page"] == 4); results.append("A")
passed("B", calculate_completeness.invoke({"valid":18,"planned":24})["completeness_percent"] == 75.0); results.append("B")
# C: reducer history is same-thread only and fresh request state clears counts.
s.resume_review("reject", thread_id="a", review_id=p["review_id"]); follow = s.submit("Follow up.", thread_id="a"); other = s.submit("Independent request.", thread_id="b")
passed("C", len(follow["messages"]) > 2 and "Follow up." not in str(other["messages"]) and follow["sample_counts"] is None); results.append("C")
# D: native interrupt then explicit approval of the exact current draft.
s2, _, _ = offline_session(); draft = s2.submit("Draft report.", thread_id="d"); pd = payload(draft); approved = s2.resume_review("approve", thread_id="d", review_id=pd["review_id"])
passed("D", approved["final_report"] == pd["draft_report"]); results.append("D")
# E: revision returns a fresh interrupt; stale ID is rejected before fresh approval.
s3, _, _ = offline_session(); first = payload(s3.submit("Draft report.", thread_id="e")); revised = payload(s3.resume_review("revise", thread_id="e", feedback="Clarify limitations.", review_id=first["review_id"]))
try: s3.resume_review("approve", thread_id="e", review_id=first["review_id"]); stale = False
except ValueError: stale = True
passed("E", stale and revised["review_id"] != first["review_id"] and s3.resume_review("approve", thread_id="e", review_id=revised["review_id"])["final_report"] == revised["draft_report"]); results.append("E")
# F: rejection never populates final_report.
s4, _, _ = offline_session(); pf = payload(s4.submit("Draft report.", thread_id="f")); passed("F", s4.resume_review("reject", thread_id="f", review_id=pf["review_id"])["final_report"] is None); results.append("F")
# G: Vision is conditionally absent/present in real graph traces.
s5, _, _ = offline_session(); no_image = s5.submit("Inspect observation.", thread_id="g0"); yes_image = s5.submit("Inspect image.", thread_id="g1", image_reference="fixture-image")
passed("G", "vision" not in [x["agent"] for x in no_image["agent_trace"]] and "vision" in [x["agent"] for x in yes_image["agent_trace"]]); results.append("G")
# H: empty fixture produces uncertainty and no fabricated source references.
s6, _, _ = offline_session([]); missing = s6.submit("EPA question.", thread_id="h"); ph = payload(missing)
passed("H", not ph["source_references"] and ph["uncertainty"] is not None); results.append("H")
print(f"Offline scenario summary: {len(results)}/8 PASS")

# Local Mermaid text is derived from the compiled graph; no remote renderer is used.
print(build_graph(GraphDependencies(*([FakeStructuredModel()] * 6), create_retrieval_tool(FixtureKnowledgeBase(FIXTURE)), calculate_completeness), checkpointer=InMemorySaver(), hitl_enabled=True).get_graph().draw_mermaid())
'''


def build_notebook() -> dict[str, object]:
    """Return the deterministic notebook document without performing runtime work."""

    cells: list[dict[str, object]] = [
        _cell("markdown", "# EcoTrace Intelligence\n\n## Intermediate standalone implementation artifact\n\nThis notebook embeds the accepted production modules verbatim at generation time. It is pending demonstration scenarios and owner-controlled runtime verification. Live execution is disabled by default.\n", "intro"),
        _cell("markdown", "## Environment and security\n\nInstall the verified project requirements in Colab before running embedded modules. Configure `OPENROUTER_API_KEY` only through Colab Secrets, an environment variable, or an uncommitted dotenv file. Do not print credentials; do not enable live mode without explicit owner approval.\n", "security"),
        _cell("code", "LIVE_MODE = False\n# This generation artifact makes no network, PDF, model, or API call.\n", "offline-config"),
        _cell("markdown", "## Embedded module loader\n\nThe loader creates an in-memory `src` package solely to preserve accepted absolute intra-project imports. It never reads a local `src` directory at notebook runtime.\n", "loader-explanation"),
        _cell("code", _bootstrap_cell(), "loader"),
    ]
    for index, (module, source) in enumerate(_ordered_sources(), start=1):
        cells.append(_cell("markdown", f"## Embedded production module: `{module}.py`\n\nThe following cell is generated directly from the accepted source and is inspectable before execution.\n", f"module-note-{index:02d}"))
        cells.append(_cell("code", _module_cell(module, source), f"module-{index:02d}-{module}"))
    cells.extend([
        _cell("markdown", "## Offline executable demonstrations\n\nScenarios A–H below use fixture evidence and deterministic fake structured models, but execute the actual embedded StateGraph, tools, checkpointer, interrupts, session validation, and review logic. Fixture results are not live EPA retrieval or live vision verification.\n", "offline-demos-note"),
        _cell("code", _demo_cell(), "offline-demos"),
        _cell("markdown", "## Optional real integrations\n\nFor owner-controlled verification only: upload the EPA PDF, call `build_or_load_knowledge_base` explicitly, and enable OpenRouter only after securely setting `OPENROUTER_API_KEY`. These actions are intentionally absent from the offline demo path.\n", "optional-real-note"),
    ])
    cells.append(_cell("markdown", "## Verification boundary\n\nOffline fixture demonstrations do not verify live EPA retrieval, ONNX downloads, OpenRouter responses, or live vision. Before owner verification, provide the EPA PDF explicitly, keep live mode off for offline tests, and use `InMemorySaver` only as process-local memory.\n", "next-steps"))
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    notebook = build_notebook()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH.relative_to(ROOT)} with {len(notebook['cells'])} cells.")


if __name__ == "__main__":
    main()
