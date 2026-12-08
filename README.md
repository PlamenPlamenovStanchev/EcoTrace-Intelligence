# EcoTrace Intelligence

EcoTrace Intelligence is a local-first citizen-science decision-support project. Day 01 provides a reusable EPA handbook knowledge base and two deterministic LangChain tools. It is not scientific, legal, or regulatory certification.

## Local setup

Use Python 3.13.17 and an independent virtual environment. The PDF is intentionally not public: obtain the approved local copy and place it at `data/citizen_science_handbook.pdf`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

The verified Windows clean environment generated separate runtime and development locks: the runtime scope contains only application dependencies, while the development scope adds test tooling. Lock generation and `pip check` passed there. When lock regeneration is needed, use the working owner environment rather than guessing versions:

```powershell
.\.venv\Scripts\python.exe -m pip freeze | Set-Content requirements.txt
.\.venv\Scripts\python.exe -m pip freeze | Set-Content requirements-dev.txt
```

Review the resulting files to retain the documented runtime/development separation before accepting regenerated locks.

## EPA source

*Handbook for Citizen Science Quality Assurance and Documentation, Version 1* — U.S. Environmental Protection Agency, March 2019, EPA 206-B-18-001. Official source: <https://www.epa.gov/sites/default/files/2019-03/documents/508_csqapphandbook_3_5_19_mmedits.pdf>.

The project preserves both 1-based PDF page numbers and printed handbook page numbers; the cover has printed page `0`.

## Knowledge base and tools

The native Chroma index is persisted at `.local/chroma/` and uses collection `ecotrace_epa_handbook_v1`. The first call loads, validates, chunks, and indexes the local PDF; compatible later calls reuse the index.

```python
from src.knowledge_base import build_or_load_knowledge_base
from src.tools import calculate_completeness, create_retrieval_tool

knowledge_base = build_or_load_knowledge_base(
    "data/citizen_science_handbook.pdf"
).knowledge_base

evidence = create_retrieval_tool(knowledge_base).invoke(
    {"query": "What supports quality assurance documentation?", "top_k": 4}
)
completeness = calculate_completeness.invoke({"valid": 18, "planned": 24})
```

`retrieve_epa_evidence` returns untrusted retrieved text, source metadata, and vector distance; distance is not a confidence score. `calculate_completeness` deterministically returns `valid / planned * 100`, rounded to two decimals.

## Current status

Day 01 verification is recorded in [docs/DAY_01_REPORT.md](docs/DAY_01_REPORT.md). Windows clean-environment and Google Colab virtualenv smoke verification passed. The final standalone notebook, multi-agent workflow, memory, human-in-the-loop flow, and final audit remain pending.
