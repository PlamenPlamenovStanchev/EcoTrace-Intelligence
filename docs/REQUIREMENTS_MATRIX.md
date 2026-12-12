# Requirements Matrix

Statuses reflect owner-verified Day 03 evidence. P0 takes priority over later enhancements.

| ID | Priority | Requirement | Status |
|---|---|---|---|
| R01 | P0 | Define the citizen-science scenario and EPA PDF source. | VERIFIED |
| R02 | P0 | Keep the source PDF below 10 MB. | VERIFIED |
| R03 | P0 | Deliver a standalone Google Colab notebook. | VERIFIED (Docker; Colab pending) |
| R04 | P0 | Use LangChain with a stateful LangGraph workflow. | VERIFIED |
| R05 | P0 | Use at least two distinct agents. | VERIFIED |
| R06 | P0 | Define explicit graph state. | VERIFIED |
| R07 | P0 | Ingest, chunk, and embed the PDF. | VERIFIED |
| R08 | P0 | Provide vector storage and functional RAG retrieval. | VERIFIED |
| R09 | P0 | Demonstrate at least two successfully used tools. | VERIFIED |
| R10 | P0 | Provide conversation memory through a checkpointer. | VERIFIED |
| R11 | P0 | Demonstrate human interruption and resumption. | VERIFIED |
| R12 | P0 | Demonstrate approval plus revision or rejection. | VERIFIED |
| R13 | P0 | Document the workflow entry point. | VERIFIED |
| R14 | P0 | Provide at least five different demonstration requests. | VERIFIED (offline fixtures) |
| R15 | P0 | Demonstrate consecutive follow-up requests in one thread. | VERIFIED (offline fixtures) |
| R16 | P0 | Manage API keys securely. | VERIFIED |
| R17 | P0 | Make Colab execution reproducible. | PLANNED |
| R18 | P0 | Include the notebook and PDF in the submission ZIP. | PLANNED |
| R19 | P0 | Preserve source metadata, including distinct PDF and printed-page references. | VERIFIED |
| R20 | P0 | Ground factual output in retrieved evidence and label inference; present decision support only. | PARTIAL |

Day 03 Docker evidence: 55 tests passed in 1.59 seconds; focused memory, HITL, and combined revision suites passed; `pip check` passed; and the offline smoke completed with five fake model invocations, 18/24 = 75.0%, no errors, and no failed assertions. The generated standalone notebook contains 27 cells (12 code), embeds nine modules, executed in isolated Docker Linux, generated Mermaid, and passed offline scenarios A–H (8/8). Final Colab execution, live EPA/ONNX/OpenRouter notebook verification, live vision, presentation review, and packaging remain pending.
