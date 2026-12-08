# Day 01 Milestone Report

## Status: verified foundation, RAG, and Colab smoke test

- Windows development: 12 tests passed in 0.26s.
- Windows clean verification: generated runtime/development locks; 12 tests passed in 0.34s; `pip check` passed; unused embedding dependencies were excluded.
- Google Colab Linux: isolated virtualenv from `requirements-dev.in`; `pip check` passed; 12 tests passed in 0.15s.
- EPA handbook: 32 pages ingested; persistent Chroma index: 162 chunks; compatible reuse passed.
- Retrieval: 3/3 page-hit checks passed; Hit Rate@4: 100% for three queries.
- Embeddings: native ONNX CPU, 384 dimensions; tokenizer-aware adaptive chunking verified; Colab ONNX CPU model passed.
- Colab retrieval: 162 chunks, compatible index reuse passed, and QAPP printed-page hits were `[5, 28, 9, 17]`.
- Tools: RAG and completeness tools passed; Windows completeness smoke tests passed 5/5.
- Quality: `pip check` and `compileall` passed.
- Measured OpenRouter baseline: 2 requests, 85 input tokens, 30 output tokens, 115 total tokens; dashboard spend rounded to USD 0.00.

## Decisions and limits

ADR-001 uses Chroma native ONNX embeddings rather than Sentence Transformers. `langchain-chroma` is intentionally omitted because the implementation uses the native Chroma API. Adaptive token-aware chunking begins at 800 characters with 120-character overlap, counts isolated untruncated/unpadded tokenizer tokens including special tokens, then recursively creates overlapping fitting segments. Index reuse is guarded by the PDF hash, source metadata, and index configuration.

No agent graph, memory/checkpointer, human-in-the-loop flow, approval/revision, full RAG generation, or final standalone notebook is implemented or accepted by this milestone. Google Colab smoke verification is **PASS**; the final audit is **PENDING**.

## Owner actions

Retain the reviewed Windows-generated locks, keep the original PDF outside the public repository, and do not expose API key values. Complete the final audit before release.
