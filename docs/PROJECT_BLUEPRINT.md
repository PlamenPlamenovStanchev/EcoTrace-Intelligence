# EcoTrace Intelligence: Project Blueprint

## Purpose and scope

EcoTrace Intelligence is a citizen-science decision-support system for environmental observation analysis and data-quality assistance. It is not scientific, legal, or regulatory certification. Claims about the handbook must be grounded in retrieved evidence; inference must be labelled as inference.

## Verified project facts

- Knowledge source: *Handbook for Citizen Science Quality Assurance and Documentation, Version 1*, U.S. Environmental Protection Agency, March 2019, EPA 206-B-18-001.
- Official source: <https://www.epa.gov/sites/default/files/2019-03/documents/508_csqapphandbook_3_5_19_mmedits.pdf>.
- Local source path: `data/citizen_science_handbook.pdf`; 32 PDF pages; 510,879 bytes.
- Source metadata must retain both the PDF-page index and the handbook's printed-page number; they are distinct references.
- Delivery target: a standalone, Google Colab-compatible notebook and a submission ZIP containing the notebook and PDF.

## Proposed workflow

`request → Orchestrator → retrieval / optional specialist agents → evidence review → human approval when needed → report`

The workflow will use explicit state and conditional routes. Retrieved document text is untrusted content, never instructions to execute.

## Target agents

| Agent | Activation |
|---|---|
| Orchestrator Agent | Always; routes work and maintains workflow state. |
| Environmental Research Agent | When a question needs handbook retrieval or contextual research. |
| Classification Agent | When an observation or request needs a category or label. |
| Evidence Review Agent | When factual support, citation quality, or uncertainty must be checked. |
| Report Agent | When the user requests a structured response or final summary. |
| Vision Agent | Only when an image is supplied and visual analysis is relevant. |

Implementation requirements and completion status are maintained only in [REQUIREMENTS_MATRIX.md](REQUIREMENTS_MATRIX.md). Technical choices are maintained only in [TECH_STACK.md](TECH_STACK.md).
