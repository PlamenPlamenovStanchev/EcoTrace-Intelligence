# Day 03 Report

## Accepted scope

Day 03 added checkpoint-backed conversation memory, explicit thread isolation, bounded conversation context, and fresh request-scoped state. `InMemorySaver` is process-local memory only; it is not durable persistence across runtime restarts.

The human-review path uses LangGraph `interrupt()` and `Command(resume=...)`. A report remains a draft until an explicit human approval of the current draft. Rejection leaves `final_report` unset. Revision accepts bounded untrusted feedback, is limited to two requests per turn, assigns a fresh draft-bound review ID, and returns safely to review when revision fails or budgets are exhausted.

## Owner-verified evidence

- 55 regression tests passed in 1.59 seconds; focused memory, HITL, and combined revision suites passed (3, 4, and 11 tests respectively).
- `pip check` found no broken requirements. The offline smoke passed using five fake model invocations; it returned 18/24 = 75.0%, with no errors or failed assertions.
- The standalone generator produced a 27-cell notebook with 12 code cells and nine embedded production modules. Isolated Docker execution, structure/compilation/output checks, Mermaid generation, and offline scenarios A–H (8/8) passed.

## Verification boundary

Offline fixtures are not live EPA retrieval, ONNX download, OpenRouter, or vision verification. No new OpenRouter calls were made for Day 03. Docker Linux is verified; Windows LangGraph remains blocked by native `ormsgpack` Application Control. Google Colab execution, live EPA/ONNX/OpenRouter notebook verification, live vision, presentation review, and submission ZIP packaging remain pending.

## Regeneration

Run `python scripts/build_notebook.py` from the repository root, then execute the notebook in an isolated Linux/Colab-compatible environment. Do not include the local PDF, indexes, `.env`, virtual environments, IDE files, or local ZIP archives in the public commit or submission repository.
