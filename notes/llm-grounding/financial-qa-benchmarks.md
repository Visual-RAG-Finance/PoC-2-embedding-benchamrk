# Note: Key Benchmarks (RGB, ALCE, FinQA, TAT-QA)

**Related Task:** [SCRUM-190](https://visual-rag.atlassian.net/browse/SCRUM-190)  
**Parent Doc:** [LITERATURE_REVIEW_LLM_GROUNDING.md](../../LITERATURE_REVIEW_LLM_GROUNDING.md)

---

## Quick Comparison Table

| Benchmark | Authors & Venue | What It Evaluates | Key Takeaway for Visual RAG |
| :--- | :--- | :--- | :--- |
| **RGB** | Chen et al. (AAAI 2024) | Noise robustness, **negative rejection**, multi-doc integration, counterfactuals | Top LLMs only reject ~45% of unanswerable English queries → proves we need `MIN_RELEVANCE_SCORE` + `NOT_COVERED`. |
| **ALCE** | Gao et al. (EMNLP 2023) | **Citation Recall** & **Citation Precision** using NLI | LLMs bluff or miss citations ~50% of the time in free text → proves we must use `[chunk-id]` tags + SQL metadata verification. |
| **FinQA** | Chen et al. (EMNLP 2021) | Multi-step **numerical reasoning** over S&P 500 10-K reports | LLMs mix up fiscal years and make arithmetic errors → proves we must require cited inputs, units, periods, and visible arithmetic. |
| **TAT-QA** | Zhu et al. (ACL 2021) | **Hybrid tabular + textual** financial QA | Real reports split facts between tables and footnotes → proves we need **Docling** + **VLM** rather than plain text extraction. |

---

## How to Use These in Your Presentation
* When justifying **Architecture / Guardrails** → cite **RGB** & **ALCE**.
* When justifying **Prompting & Visual/Table Handling** → cite **FinQA** & **TAT-QA**.
