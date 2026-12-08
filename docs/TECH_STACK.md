# Technical Stack and Design Decisions

## Verified environment facts

- Windows, PowerShell, and PyCharm.
- Python 3.13.17; pip 26.3; independent `.venv`.
- Git/GitHub on the `main` branch; public repository.
- Target libraries/services: LangChain, LangGraph, OpenRouter through ChatOpenAI, Chroma, Pydantic, TypedDict, and pytest.
- Local embeddings are preferred. Verified local versions: `chromadb 1.5.9` and `onnxruntime 1.32.0`. The `pypdf` and `langchain-text-splitters` lock versions must be verified once the local virtual environment launches again.

## ADR-001: Local embedding backend

**Status:** Accepted (2026-12-08)

Sentence Transformers could not run on Windows because Application Control blocked `kernels._rust`. The knowledge base therefore uses Chroma's native `ONNXMiniLM_L6_V2` backend for the `all-MiniLM-L6-v2` model, with `CPUExecutionProvider`. The verified embedding dimension is 384 and normalized embeddings are enabled. Application code must not use `sentence-transformers`, `langchain-huggingface`, `transformers`, `torch`, or `kernels`; Windows security policies must not be disabled. Google Colab virtualenv smoke verification passed with ONNX CPU embeddings, Chroma index creation/reuse, and both tools. Final standalone-notebook verification remains pending.

`langchain-chroma` is not required: the implementation uses Chroma's verified native API directly. The Chroma collection contains 162 chunks after Day 01 indexing; compatible persistent-index reuse is verified.

Windows runtime and development lock files were generated and verified in a clean environment. Colab recovered isolation by creating a virtualenv and installing from `requirements-dev.in`; `pip check` passed in both verification environments.

## Proposed technical decisions

| Area | Proposed decision |
|---|---|
| Graph | `StateGraph` with `TypedDict` state, conditional routing, and runtime context where useful. |
| Agents | Use `create_agent()` for relevant specialist roles; use deterministic Python functions where LLM reasoning is unnecessary. |
| Structured data | Use Pydantic structured outputs at agent boundaries. |
| Retrieval | Load the PDF through `pypdf`; initially split each page through `RecursiveCharacterTextSplitter` (800-character chunks, 120-character overlap); retain source metadata; query Chroma with bounded context. |
| Adaptive chunking | Count isolated ONNX tokenizer tokens with special tokens included and truncation/padding disabled. Recursively halve only oversized segments with character overlap until every final segment fits; final IDs are generated after adaptation. |
| Vector index | Persist Chroma at `.local/chroma/`, collection `ecotrace_epa_handbook_v1`; use a hash/configuration manifest, including the adaptive policy, to reuse only compatible embeddings. |
| Embeddings | Chroma native `ONNXMiniLM_L6_V2` using `CPUExecutionProvider`; retain strict final tokenizer-limit validation before insertion. |
| Memory and HITL | Use `InMemorySaver`, `interrupt()`, and `Command(resume=...)`. |
| Tool 1 | Proposed RAG retrieval tool returning evidence with PDF-page and printed-page fields. |
| Tool 2 | Proposed deterministic data-completeness calculation tool: calculate completed required observation fields divided by total required fields; return missing fields and the transparent fraction/percentage. |
| Secrets | Read `OPENROUTER_API_KEY` only from environment variables or Colab Secrets; `.env.example` contains placeholders only. |

The tools and all other technical choices above are proposals, not implemented or verified behavior. Implementation obligations are listed in [REQUIREMENTS_MATRIX.md](REQUIREMENTS_MATRIX.md).
