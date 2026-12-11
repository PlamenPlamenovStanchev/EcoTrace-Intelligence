# Requirements Matrix

Statuses below reflect verified Day 01 evidence only. P0 takes priority over later enhancements.

| ID | Priority | Requirement | Status |
|---|---|---|---|
| R01 | P0 | Define the citizen-science scenario and EPA PDF source. | VERIFIED |
| R02 | P0 | Keep the source PDF below 10 MB. | VERIFIED |
| R03 | P0 | Deliver a standalone Google Colab notebook. | PLANNED |
| R04 | P0 | Use LangChain with a stateful LangGraph workflow. | VERIFIED |
| R05 | P0 | Use at least two distinct agents. | VERIFIED |
| R06 | P0 | Define explicit graph state. | VERIFIED |
| R07 | P0 | Ingest, chunk, and embed the PDF. | VERIFIED |
| R08 | P0 | Provide vector storage and functional RAG retrieval. | VERIFIED |
| R09 | P0 | Demonstrate at least two successfully used tools. | VERIFIED |
| R10 | P0 | Provide conversation memory through a checkpointer. | PLANNED |
| R11 | P0 | Demonstrate human interruption and resumption. | PLANNED |
| R12 | P0 | Demonstrate approval plus revision or rejection. | PLANNED |
| R13 | P0 | Document the workflow entry point. | VERIFIED |
| R14 | P0 | Provide at least five different demonstration requests. | PLANNED |
| R15 | P0 | Demonstrate consecutive follow-up requests in one thread. | PLANNED |
| R16 | P0 | Manage API keys securely. | VERIFIED |
| R17 | P0 | Make Colab execution reproducible. | PLANNED |
| R18 | P0 | Include the notebook and PDF in the submission ZIP. | PLANNED |
| R19 | P0 | Preserve source metadata, including distinct PDF and printed-page references. | VERIFIED |
| R20 | P0 | Ground factual output in retrieved evidence and label inference; present decision support only. | PARTIAL |

Verified evidence includes the Day 01 PDF/RAG foundation plus the Docker Linux Day 02 workflow: 44 regression tests, 15 targeted recovery tests, offline smoke, and a five-invocation live OpenRouter smoke. The six-role sequential graph preserved source metadata, calculated 18/24 as 75.0%, skipped Vision without an image, and produced an unapproved draft. The final standalone notebook, memory, HITL, approval/revision, live vision verification, and final Colab compatibility remain **PENDING**. The full source identity and agent scope are in [PROJECT_BLUEPRINT.md](PROJECT_BLUEPRINT.md); acceptance evidence is defined in [ACCEPTANCE_CRITERIA.md](ACCEPTANCE_CRITERIA.md).
