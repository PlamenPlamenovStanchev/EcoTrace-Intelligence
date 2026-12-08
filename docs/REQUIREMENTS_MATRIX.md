# Requirements Matrix

Statuses below reflect verified Day 01 evidence only. P0 takes priority over later enhancements.

| ID | Priority | Requirement | Status |
|---|---|---|---|
| R01 | P0 | Define the citizen-science scenario and EPA PDF source. | VERIFIED |
| R02 | P0 | Keep the source PDF below 10 MB. | VERIFIED |
| R03 | P0 | Deliver a standalone Google Colab notebook. | PLANNED |
| R04 | P0 | Use LangChain with a stateful LangGraph workflow. | PLANNED |
| R05 | P0 | Use at least two distinct agents. | PLANNED |
| R06 | P0 | Define explicit graph state. | PLANNED |
| R07 | P0 | Ingest, chunk, and embed the PDF. | VERIFIED |
| R08 | P0 | Provide vector storage and functional RAG retrieval. | VERIFIED |
| R09 | P0 | Demonstrate at least two successfully used tools. | VERIFIED |
| R10 | P0 | Provide conversation memory through a checkpointer. | PLANNED |
| R11 | P0 | Demonstrate human interruption and resumption. | PLANNED |
| R12 | P0 | Demonstrate approval plus revision or rejection. | PLANNED |
| R13 | P0 | Document the workflow entry point. | PLANNED |
| R14 | P0 | Provide at least five different demonstration requests. | PLANNED |
| R15 | P0 | Demonstrate consecutive follow-up requests in one thread. | PLANNED |
| R16 | P0 | Manage API keys securely. | PLANNED |
| R17 | P0 | Make Colab execution reproducible. | PLANNED |
| R18 | P0 | Include the notebook and PDF in the submission ZIP. | PLANNED |
| R19 | P0 | Preserve source metadata, including distinct PDF and printed-page references. | VERIFIED |
| R20 | P0 | Ground factual output in retrieved evidence and label inference; present decision support only. | PARTIAL |

Verified evidence: 32-page PDF ingestion, 162 indexed chunks, compatible index reuse, 3/3 retrieval page-hit checks, ONNX CPU embeddings, and both tools. Current Colab virtualenv smoke verification is **PASS**. The final standalone notebook and final audit remain **PENDING**; agent workflow, memory, and HITL requirements remain planned. The full source identity and agent scope are in [PROJECT_BLUEPRINT.md](PROJECT_BLUEPRINT.md); acceptance evidence is defined in [ACCEPTANCE_CRITERIA.md](ACCEPTANCE_CRITERIA.md).
