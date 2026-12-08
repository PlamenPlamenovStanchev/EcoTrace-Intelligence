# Development Plan

## Fixed schedule

| Date | Focus |
|---|---|
| 2026-12-08 | Foundation and RAG. |
| 2026-12-09 | No project work. |
| 2026-12-10 | No project work. |
| 2026-12-11 | Multi-agent core. |
| 2026-12-12 | Memory, human-in-the-loop, and P0 completion gate. |
| 2026-12-13 | Advanced features and quality. |
| 2026-12-14 | Academic edition and final verification. |
| 2026-12-15 | Final polish and submission only; internal deadline 14:00, final deadline 16:00 Europe/Sofia. |

## Planned sequence

1. Establish reproducible PDF ingestion, metadata retention, embeddings, Chroma retrieval, and the notebook entry point.
2. Add the explicit LangGraph state, Orchestrator, Research, Classification, Evidence Review, and Report paths; leave Vision conditional.
3. Add checkpointer memory, approval interruption/resumption, revision/rejection, and demonstrations to complete every P0 item by December 12.
4. Verify quality, package the notebook with the PDF, and perform final academic checks after P0 completion.

Budget controls: no paid API use without authorization; use mocked LLM calls for automated tests; reuse embeddings/indexes; cap context, retries, and loops; record actual rather than assumed spend.

Requirement ownership and status are maintained in [REQUIREMENTS_MATRIX.md](REQUIREMENTS_MATRIX.md), not duplicated here.
