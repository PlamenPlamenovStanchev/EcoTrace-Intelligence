# Technical Stack and Design Decisions

## Implemented and verified components

- Windows, PowerShell, and PyCharm; Python 3.13.17, pip 26.3, and an independent `.venv`.
- PDF ingestion with `pypdf`, character chunking through `langchain-text-splitters`, and source metadata that distinguishes PDF and printed-page references.
- Native Chroma persistence at `.local/chroma/`, collection `ecotrace_epa_handbook_v1`; Day 01 verified 32 ingested pages, 162 chunks, compatible index reuse, and 3/3 retrieval page-hit checks.
- Native ONNX CPU embeddings with 384 dimensions, plus the verified deterministic retrieval and completeness tools.
- Runtime and development locks generated in a clean Windows environment; `pip check` and 12 automated tests passed there and in the Google Colab Linux virtualenv smoke verification.
- `src/state.py` defines the explicit `EcoTraceState` LangGraph contract. It uses the `add_messages` reducer for checkpoint-compatible LangChain messages; its remaining fields hold JSON-compatible request, routing, evidence, review, report, approval, and bounded-execution data. `create_initial_state()` returns fresh lists for every request.
- Docker Linux (Python 3.13.18) verified the compiled sequential `StateGraph`, all six roles, 44 regression tests, offline smoke, and a retry-free five-invocation OpenRouter smoke using `google/gemini-2.5-flash-lite`. The final smoke route was research, deterministic classification, evidence review, then report; Vision was skipped without an image and `final_report` remained `None`.
- The orchestrator validates model routes but deterministically adds EPA/handbook research plus evidence review and classification for explicit valid sample counts. `calculate_completeness` receives only parsed state counts, never LLM-generated counts. Missing/invalid counts and malformed routes retain separate, sanitized diagnostics.

### Direct dependency pins

The following are the actual direct pins in the existing input files; transitive pins are recorded in `requirements.txt` and `requirements-dev.txt`.

| Scope | Dependency | Version |
|---|---|---|
| Runtime | python-dotenv | 1.2.4 |
| Runtime | langchain-openai | 1.8.8 |
| Runtime | langchain-core | 1.9.2 |
| Runtime | langchain | 1.5.3 |
| Runtime | langgraph | 1.3.2 |
| Runtime | pydantic | 2.14.4 |
| Runtime | pypdf | 7.3.1 |
| Runtime | langchain-text-splitters | 1.2.0 |
| Runtime | chromadb | 1.5.9 |
| Runtime | onnxruntime | 1.32.0 |
| Runtime | tokenizers | 0.23.3 |
| Development | pytest | 9.2.0 |

## ADR-001: Local embedding backend

**Status:** Accepted (2026-12-08)

Sentence Transformers could not run on Windows because Application Control blocked `kernels._rust`. The knowledge base therefore uses Chroma's native `ONNXMiniLM_L6_V2` backend for the `all-MiniLM-L6-v2` model, with `CPUExecutionProvider`. The verified embedding dimension is 384 and normalized embeddings are enabled. Application code must not use `sentence-transformers`, `langchain-huggingface`, `transformers`, `torch`, or `kernels`; Windows security policies must not be disabled. Google Colab virtualenv smoke verification passed with ONNX CPU embeddings, Chroma index creation/reuse, and both tools. Final standalone-notebook verification remains pending.

`langchain-chroma` is not required: the implementation uses Chroma's verified native API directly. The Chroma collection contains 162 chunks after Day 01 indexing; compatible persistent-index reuse is verified.

Windows runtime and development lock files were generated and verified in a clean environment. Colab recovered isolation by creating a virtualenv and installing from `requirements-dev.in`; `pip check` passed in both verification environments.

## Accepted technical decisions

- ADR-001 selects Chroma native ONNX embeddings rather than Sentence Transformers because Windows Application Control blocks `kernels._rust`.
- `langchain-chroma` is intentionally omitted because the implementation uses the native Chroma API.
- Secrets are read only from `OPENROUTER_API_KEY` environment variables or Colab Secrets; `.env.example` contains placeholders only.
- Windows Application Control blocks the native `ormsgpack` module: dependency installation and `pip check` succeed, but LangGraph imports fail in that environment. Docker Linux imports of `ormsgpack`, `create_agent`, `StateGraph`, `add_messages`, `InMemorySaver`, `interrupt`, and `Command` are owner-verified. Do not repair the Windows environment or alter security policies.
- Day 03 uses optional injected `InMemorySaver` checkpointing. It retains reducer-managed conversation messages per explicit thread ID but is process-local and non-durable. Every new request resets routing, evidence, calculations, images, traces, reports, and approval fields.
- Human review uses native `interrupt()` and `Command(resume=...)`. Only explicit approval of the current draft sets `final_report`; rejection leaves it unset. Revisions require bounded, untrusted human feedback, are capped at two per request, receive a fresh draft-bound review ID, and safely return the existing draft for review if the revision model fails or its budget is exhausted.
- `scripts/build_notebook.py` embeds the nine accepted modules verbatim into a standalone nbformat 4.5 notebook. It defaults to offline fixtures; live EPA/ONNX, OpenRouter, and vision remain explicit owner-controlled work.

## Planned components

| Area | Proposed decision |
|---|---|
| Graph extensions | Add runtime context only when a later requirement needs it. |
| Agent extensions | Add specialist capabilities only when a later requirement needs them; preserve deterministic functions where LLM reasoning is unnecessary. |
| Structured data | Use Pydantic structured outputs at agent boundaries. |
| Memory and HITL | Use `InMemorySaver`, `interrupt()`, and `Command(resume=...)`. |
| Tool 1 | Extend the verified RAG retrieval tool only when the planned graph requires it. |
| Tool 2 | Extend the verified deterministic completeness tool only when the planned graph requires it. |

The shared graph state, six specialist roles, and compiled workflow are implemented and verified in Docker Linux. Conversation memory, human-in-the-loop interruption/resumption, approval/revision or rejection, live vision verification, and the final standalone Google Colab notebook remain planned. Windows Application Control blocks native `ormsgpack`: dependencies can install and `pip check` can pass, but LangGraph imports fail there. Docker Linux is the verified alternative; do not claim Windows LangGraph compatibility. Implementation obligations and statuses are listed in [REQUIREMENTS_MATRIX.md](REQUIREMENTS_MATRIX.md).
