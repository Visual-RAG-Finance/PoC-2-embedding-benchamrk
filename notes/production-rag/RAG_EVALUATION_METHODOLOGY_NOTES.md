# How to Evaluate a RAG Pipeline — Methodology Notes & Mapping to Group 24

**Source Article:** *How to Evaluate a RAG Pipeline* by OpenRouter (Dec 7, 2026)  
**Purpose:** Structured evaluation methodology guide to make Group 24's Finance Visual Document RAG benchmark and Capstone report rigorous, reproducible, and defense-ready.

---

## 1. Core Principle: Test Retrieval and Generation Separately

When a RAG bot gives a wrong answer, the final answer alone never tells you **which stage broke**:
- **Retrieval failure:** The gold chunk never reached the Top-K context sent to the LLM.
- **Generation failure:** The gold chunk *was* in the prompt, yet the LLM misread it, hallucinated, or formatted the answer wrong.

```mermaid
flowchart TD
    W[Wrong Final Answer] --> U{Is the question<br/>unanswerable?}
    U -->|Yes: model guessed<br/>instead of NOT_COVERED| G1[Generation / Gating Failure]
    U -->|No: answerable| C{Was the gold chunk<br/>in Top-5 context?}
    C -->|No| R[Retrieval or Reranker Failure]
    C -->|Yes| G2[Generation / Prompt Failure]
```

> **Key Insight (No LLM-as-a-Judge Needed for Exact Answers):** When test questions have deterministic answers—exact numbers, codes, calculations, or `NOT_COVERED`—a simple Python script grades every stage objectively, reproducibly, and for free (no noisy LLM judge needed).

---

## 2. How to Design a High-Signal Evaluation Dataset

For every test item, record two ground-truth fields:
1. **`gold_chunk_ids` / `expected_pages`:** Where the answer lives (empty `[]` for unanswerable questions).
2. **`expected_answer`:** Exact value + unit, calculated result, or `NOT_FOUND` / `NOT_COVERED`.

### The 5-Bucket Dataset Pattern (Adapted to Finance)

| OpenRouter Bucket (215 Qs) | Purpose | Direct Equivalent for Group 24 (Finance PDFs) |
| :--- | :--- | :--- |
| **1. Simple Lookups** (140) | Baseline factual retrieval | Single financial figure lookups (`"What was Apple's 2024 iPhone net sales?"`) |
| **2. Version Traps** (10) | Old vs. current document conflict | **Period / Restatement Traps** (`FY2024` vs. `FY2023`, or GAAP vs. non-GAAP figures) |
| **3. Code-Only Queries** (30) | Sparse exact-match stress test (`SA-7955`) | **Financial Codes & Negatives** (`(4,890)`, `(10,566)`, `10-K`, `Item 1A`, `FY2024`) |
| **4. Arithmetic / Calculation** (20) | Retrieve value + compute accurately | **Financial Calculations** (YoY % change, gross margin %, sum of segments from cited figures) |
| **5. Unanswerable (`NOT_FOUND`)** (15) | Test strict refusal / anti-hallucination | **Out-of-Scope / Missing Company (`NOT_COVERED`)** (e.g., asking about Tesla when only 6 other reports exist, or asking for stock forecasts) |

---

## 3. Three-Stage Evaluation Protocol

### Stage 1 — Retrieval Evaluation (`Recall@K` & `MRR`)
- **`Recall@K`:** % of answerable questions where the gold chunk appears in Top `K` (`Recall@5` = upper bound on what the LLM can ever answer; `Recall@20` / `Recall@30` = what the reranker can rescue).
- **`MRR@10`:** Average `1 / rank` of the first gold chunk (rewards putting the answer at `#1` instead of `#5`).
- **OpenRouter Finding:** Dense search put the gold chunk in Top 5 for 97%–99.5% of questions, and **100% of misses were exact-code queries**—matching Group 24's exact finding that `BGE-M3` alone struggled most on `exact_number` (`(4,890)`).

### Stage 2 — Reranker Evaluation (Before vs. After on Identical Candidates)
- Pass the exact same Top-20 / Top-30 candidates into the reranker and measure **`Recall@1`, `Recall@5`, `MRR`**, plus **latency and resource cost**.
- **OpenRouter Finding:** Reranking lifted `Recall@1` from **86.5% → 97%–99%**, fixed **30/30** error-code queries, and cut version-trap errors in half—matching Group 24's finding where `BAAI/bge-reranker-v2-m3` lifted `Recall@5` from **70% → 85%** and `exact_code` to **100%**.

### Stage 3 — Generation & "Oracle Context" Fault Isolation
Run every question through the Answer LLM under **3 context conditions**:
1. **Top-5 from Retriever** (baseline end-to-end)
2. **Top-5 after Reranker** (full RAG pipeline)
3. **Oracle Context** (`gold chunk` guaranteed in prompt + 4 retrieved chunks)

**How to read the Oracle test:**
- Wrong in **Retrieved**, Right in **Oracle** → **Retrieval/Reranker problem**.
- Wrong even in **Oracle** → **LLM / Prompt formatting problem** (in OpenRouter's run, **8 of 11** wrong answers had the gold chunk right in front of the model, mostly due to prompt/formatting ambiguity!).

---

## 4. Per-Stage Resource & Cost Accounting

Always report **accuracy AND cost/latency side-by-side** for every stage:
- In OpenRouter's cloud API run, **reranking was 24×–78× more expensive** than LLM generation when using Cohere Rerank.
- In Group 24's **on-premise local run** ([retrieval-findings.md](retrieval-findings.md)), **CPU reranking was the latency bottleneck** (`48.4 s/query` un-truncated vs. `3.6 ms` BM25 and `2.18 s` Ollama CPU embedding)—proving why GPU `fp16` (or `max_length=512` on CPU) is essential.

---

## 5. Actionable Upgrades for Group 24's Capstone Benchmark Report

| Practice From Article | How to Apply Directly in Group 24 (`evaluation/` & `retrieval-findings.md`) |
| :--- | :--- |
| **1. Add `NOT_COVERED` + Arithmetic + Period-Trap Buckets** | Expand [test_queries.json](data/test_queries.json) from 20 to **40–50+ queries** by adding:<br>• **Period traps** (`2024` vs. `2023` figures on the same table)<br>• **Calculation queries** (e.g., YoY revenue growth %, operating margin %)<br>• **10–15 Unanswerable queries** (`expected_pages: []`, `expected_answer: "NOT_COVERED"`) to tune `MIN_RELEVANCE_SCORE` |
| **2. Run the Oracle Context Test in M2/M3** | When evaluating `Qwen3 4B` vs. `Qwen3 8B`, run both **Hybrid+Reranked Top-5** and **Oracle Top-5** so your Capstone defense cleanly separates *retrieval errors* from *LLM/prompt errors*. |
| **3. Prefix Every Chunk With Its Header** | OpenRouter started every chunk with its page title; Group 24 should prepend `[Company | Document | Section | Page]` to prevent cross-company confusion on tables. |
| **4. Report Recall@1 alongside Recall@5, Recall@20 & MRR** | Adding `Recall@1` makes the reranker's promotion power immediately obvious to Capstone judges. |
| **5. Keep Script-Based Grading** | Use deterministic Python checks for exact financial figures, units, periods, chunk-ID citations, and `NOT_COVERED` abstention—zero cloud API dependency. |
