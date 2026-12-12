# EcoTrace Intelligence

EcoTrace Intelligence is a local-first citizen-science decision-support project. Day 01 provides a reusable EPA handbook knowledge base and two deterministic LangChain tools. It is not scientific, legal, or regulatory certification.

## Local setup

Use Python 3.13.17 and an independent virtual environment. The PDF is intentionally not public: obtain the approved local copy and place it at `data/citizen_science_handbook.pdf`.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

The verified Windows clean environment generated separate runtime and development locks: the runtime scope contains only application dependencies, while the development scope adds test tooling. Lock generation and `pip check` passed there. When lock regeneration is needed, create a **clean isolated environment**; do not generate both locks from the development environment. Use this verified order:

```powershell
py -3.13 -m venv .local\lock-venv
.\.local\lock-venv\Scripts\python.exe -m pip install -r requirements.in
.\.local\lock-venv\Scripts\python.exe -m pip freeze | Set-Content requirements.txt
.\.local\lock-venv\Scripts\python.exe -m pip install -c requirements.txt -r requirements-dev.in
.\.local\lock-venv\Scripts\python.exe -m pip freeze | Set-Content requirements-dev.txt
.\.local\lock-venv\Scripts\python.exe -m pip check
.\.local\lock-venv\Scripts\python.exe -m pytest -q
```

Review the resulting files to retain the documented runtime/development separation before accepting regenerated locks. The runtime lock is generated before development dependencies are installed; the runtime lock is then used as a constraint when generating the development lock.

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

`retrieve_epa_evidence` returns untrusted retrieved text, source metadata, and vector distance; distance is not a confidence score. `calculate_completeness` deterministically calculates `valid / planned * 100`, rounds it to two decimal places, and returns `valid`, `planned`, and `completeness_percent`.

## Current status

Day 01 verification is recorded in [docs/DAY_01_REPORT.md](docs/DAY_01_REPORT.md); Day 02 evidence is recorded in [docs/DAY_02_REPORT.md](docs/DAY_02_REPORT.md). Docker Linux verified the six-role sequential LangGraph workflow, 44 regression tests, offline smoke, and a five-invocation live OpenRouter smoke. A request with 18 valid samples out of 24 planned samples produced the deterministic completeness result `75.0%`; Vision was correctly skipped without an image and the report remained unapproved.

Day 03 owner verification added checkpoint-backed conversation memory, explicit thread isolation, native LangGraph human review, approval/rejection, and a maximum of two feedback-guided revisions. `InMemorySaver` is process-local only: it does not persist across runtime restarts. A standalone notebook is generated with `python scripts/build_notebook.py`; it embeds the nine accepted production modules and defaults to offline fixture demonstrations. Docker Linux executed all 27 notebook cells and scenarios A–H (8/8) successfully. This does not verify live EPA/ONNX retrieval, OpenRouter, or live vision in Colab.

Windows Application Control blocks native `ormsgpack`, so LangGraph imports are not supported in the Windows runtime. Use the verified Docker Linux runtime for graph verification.

## Workflow entry point

The explicitly invoked smoke workflow is `python -m src.live_smoke`. It defaults to deterministic offline structured models; `--live` is the explicit OpenRouter opt-in. Run it in the verified Docker Linux environment with explicit PDF and index paths. The session workflow adds checkpoint memory and human review; only an explicit human approval of the current draft may populate `final_report`.
