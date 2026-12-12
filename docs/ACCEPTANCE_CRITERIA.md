# Acceptance Criteria

## Day 03 owner-verified evidence

- Docker Linux regression: 55 passed in 1.59 seconds; memory 3 passed, HITL 4 passed, and combined memory/HITL/revision 11 passed. `pip check` reported no broken requirements.
- The offline integration smoke passed with five fake model invocations, no errors or failed assertions, and deterministic completeness of 18/24 = 75.0%.
- Checkpoint memory, thread isolation, bounded history, native interruption/resumption, approval, rejection, bounded revision, stale draft-ID protection, and revision-failure safety are verified offline.
- `python scripts/build_notebook.py` generated a 27-cell, 12-code-cell standalone notebook embedding nine modules. Structure, compilation, cleared outputs, repository-import isolation, Mermaid generation, and isolated Docker execution all passed. Offline scenarios A–H passed 8/8.
- No new live OpenRouter calls occurred during Day 03 verification. Final Google Colab execution, live EPA/ONNX/OpenRouter notebook verification, and live vision remain pending.

## Day 02 accepted evidence

| Check | Acceptance evidence |
|---|---|
| Runtime | Docker Linux Python 3.13.18 imported and ran LangChain 1.5.3 and LangGraph 1.3.2. Windows LangGraph imports remain unsupported because Application Control blocks native `ormsgpack`. |
| Workflow | A compiled sequential `StateGraph` ran the Orchestrator, Research, Classification, Evidence Review, and Report roles. Vision remained conditional and was skipped without an image. |
| Routing recovery | The live model's requested `environmental_research -> report` route was deterministically expanded to research, classification, evidence review, and report for the EPA completeness scenario. |
| Completeness | Explicit state counts `18` valid and `24` planned invoked the deterministic tool and returned `75.0%`; missing or invalid counts are not fabricated. |
| Safety | Malformed routing and sample-count diagnostics remain distinct; report output remains an unapproved draft. |
| Verification | Full regression: 44 passed. Targeted recovery regression: 15 passed. Offline and live smokes passed; the live smoke used five model invocations with retries disabled. Token usage and API cost remain unverified. |

Memory/checkpointer behavior, HITL interruption/resumption, approval/revision or rejection, live vision, standalone Colab verification, five demonstrations, follow-up threads, and the final ZIP are not accepted by this evidence.

## Day 01 documentation acceptance

ETI-D01-T02 documentation is acceptable when the five requested documents exist, are in English, and the following checks can be made from them:

| Check | Acceptance evidence |
|---|---|
| Source documentation | EPA 206-B-18-001, the official URL, local path, page count, size, and PDF-versus-printed-page distinction are stated. |
| Requirement coverage | R01 through R20 are present and P0-prioritized; statuses reflect the evidence available at the relevant milestone. |
| Architecture | Six target agents are named with conditional activation, and the workflow identifies explicit state and evidence review. |
| Tool planning | RAG retrieval and the deterministic data-completeness calculation are defined as the two proposed tools. |
| Schedule | December 9 and 10 remain free; P0 completion is targeted by December 12. |
| Fact discipline | Verified environment facts are separated from proposed technical decisions; no implementation is claimed. |
| Scope discipline | No executable code, installations, API calls, commits, pushes, or changes outside the five requested documentation files. |

This document records the documentation task and verified Day 01 foundation evidence only. Product-level evidence for the remaining requirements will be collected when the corresponding implementation work is performed.

## Day 01 verified evidence

- Windows development: 12 tests passed in 0.26s. Windows clean verification: generated runtime/development locks, 12 tests passed in 0.34s, and `pip check` passed.
- Google Colab Linux: isolated virtualenv installed from `requirements-dev.in`; `pip check` passed and 12 tests passed in 0.15s.
- The 32-page local EPA PDF produced a persistent 162-chunk Chroma index; compatible reuse passed.
- Retrieval page-hit checks passed 3/3 (Hit Rate@4: 100%); native ONNX CPU embeddings have 384 dimensions.
- Colab ONNX CPU model, 162-chunk index, index reuse, RAG tool, and completeness tool all passed; QAPP printed-page hits were `[5, 28, 9, 17]`.
- Windows completeness smoke tests passed 5/5; `compileall` passed; unused embedding dependencies were excluded.

Current Google Colab smoke verification is **PASS**. The final standalone notebook and final audit are **PENDING**. Agent workflow, checkpointer memory, human interruption/resumption, approval/revision, and full RAG generation are not accepted by this Day 01 evidence.
