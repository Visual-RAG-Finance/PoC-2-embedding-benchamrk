# Local Financial RAG Architecture Benchmark — Design & Protocol

**Project:** Finance Visual Document RAG Assistant (Group 24 — Capstone I/II)  
**Scope:** End-to-end local benchmarking of competing RAG architectures on real English financial PDFs (100% on-premise, zero cloud APIs).  
**Aligned With:** [PLAN.md](../PLAN.md) · [TECH_STACK.md](../TECH_STACK.md) · [LOCAL_RAG_ARCHITECTURE.md](../LOCAL_RAG_ARCHITECTURE.md) · [STORY2_FINAL_BENCHMARK_REPORT.md](../../poc-embedding-models/STORY2_FINAL_BENCHMARK_REPORT.md)

---

## 1. Why This Benchmark Exists (Beyond Story 2)

Our Story 2 PoC validated the **retrieval-only** backbone (`BGE-M3 + BM25/FTS + RRF + bge-reranker-v2-m3`) and proved two critical facts:
1. Text/table retrieval is strong and lightweight on digital pages (`93.3%` Hit@5, `6.03 MB` index), but hits a hard ceiling without OCR (`pdfplumber` missed zero-text scanned pages).
2. Retrieval metrics alone cannot prove **end-to-end financial QA accuracy** (value + currency + unit + period), **citation fidelity**, **VLM visual reading**, or **real-world latency/VRAM** on local hardware.

This document defines a **clean, reproducible, end-to-end benchmark architecture** to compare complete local RAG architectures head-to-head on the **same real financial PDF(s)** and **same frozen question set**.

---

## 2. Competing RAG Architectures to Benchmark

To make the comparison scientifically defensible, every architecture is evaluated as a complete pipeline from **raw PDF → validated answer + citations** (plus an Oracle control):

| ID | Architecture Name | Ingestion & Parsing | Retrieval & Ranking | Reading & Generation | Purpose in Benchmark |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **Arch A** | **Naive Dense RAG** *(Baseline)* | Digital text extraction only (`PyMuPDF` / `pdfplumber`), fixed-size chunks | `BGE-M3` dense only (Top-5) | `Qwen3` (text only) | Establishes the lower bound; shows why naive RAG fails on financial tables, exact figures, and scans. |
| **Arch B** | **Hybrid + OCR + Rerank RAG** *(Text/Table Backbone)* | `Docling + Tesseract OCR` (scanned pages only), `recursive_500t` contextual chunks + Markdown tables | `BGE-M3` + `PostgreSQL FTS` + `RRF (k=60)` → `bge-reranker-v2-m3` (Top-20 → Top-5) + `MIN_RELEVANCE_SCORE` gate | `Qwen3` + strict citation check + `NOT_COVERED` gate | Tests our Story 2 retrieval backbone once paired with Story 1 OCR and strict grounded generation. |
| **Arch C** | **Selective Multimodal Hybrid RAG** *(Proposed Production)* | Same as **Arch B** + PyMuPDF figure/table crops + ingest-time VLM figure descriptions | Same as **Arch B** | Same as **Arch B**, **plus** selective `Qwen2.5-VL` call *only* when a Top-5 hit is a figure/chart, complex table, or low-confidence scan | Evaluates our target production architecture from [TECH_STACK.md](../TECH_STACK.md) §2. |
| **Arch D** | **Vision-First RAG** *(Story 3 Reference)* | Render every page to PNG (`768 px` / high-res) | `ColQwen2` (4-bit NF4) patch retrieval (Top-5 pages) | `Qwen2.5-VL` full-page reading | Reference benchmark for visual-only retrieval vs. selective hybrid routing. |
| **Arch O** | **Oracle Context** *(Diagnostic Upper Bound)* | Verified gold page / gold chunk injected directly | *Bypassed (100% recall)* | `Qwen3` / `Qwen2.5-VL` with identical prompt & citation check | Separates **retrieval failures** from **LLM/VLM reading or math failures**. |

---

## 3. End-to-End Benchmark System Architecture

```mermaid
flowchart TB
    subgraph Frozen["1. Frozen Benchmark Inputs (Identical Across All Architectures)"]
        PDF["Real Financial PDF(s)<br/>(Annual Reports / Financial Statements:<br/>Digital Prose · Dense Tables · Charts · Scans)"]
        QSET["Frozen Ground-Truth Dataset<br/>(30+ Questions: Value, Currency, Unit, Period,<br/>Gold Pages, Evidence Type, Answerability)"]
        ENV["Pinned Hardware & Model Config<br/>(CPU/GPU Tier · Ollama Tag · temp=0.0 · think=false)"]
    end

    subgraph Harness["2. Swappable Architecture Harness (1 Architecture Per Run)"]
        ING["Offline Ingestion Pipeline<br/>Parse / OCR / Chunk / Embed / Index"]
        IDX[("Local Index & Artifacts<br/>PostgreSQL+pgvector / SQLite / Disk PNGs")]
        RET["Online Retrieval & Gate<br/>Dense / Hybrid RRF / Rerank / Score Threshold"]
        VIS{"Visual Hit?<br/>(Arch C only)"}
        VLM["Local VLM<br/>(Qwen2.5-VL on Cropped Region)"]
        LLM["Local Answer LLM<br/>(Qwen3 · Evidence-Only · Chunk IDs)"]
        VAL["Citation & Grounding Validator<br/>Drop Unretrieved Citations · Detect NOT_COVERED"]
    end

    subgraph Measure["3. Isolated Profiler & Evaluator (Separate OS Processes)"]
        PROF["Resource Profiler<br/>Index Time · Disk Size · Peak RAM/VRAM · Avg/P95 Latency"]
        EVAL["Automated + Rubric Evaluator<br/>Recall@5 · MRR · Numerical Acc · Citation Acc · OOS Refusal"]
        DIAG["Failure Attribution<br/>Parse/OCR · Chunking · Retrieval · Visual · Generation"]
    end

    PDF --> ING --> IDX
    ENV --> ING
    ENV --> RET
    QSET --> RET
    IDX --> RET
    RET -->|"Top-5 Evidence"| VIS
    RET -->|"Score < MIN_RELEVANCE_SCORE"| VAL
    VIS -->|Yes| VLM --> LLM
    VIS -->|No| LLM
    LLM --> VAL
    ING -.-> PROF
    RET -.-> PROF
    VAL --> EVAL --> DIAG
    PROF --> OUT["Master Architecture Scorecard & Defense Report"]
    DIAG --> OUT
```

### Key Architectural Principles
1. **Strict Stage Isolation:** Offline ingestion (`index-time`) and online QA (`query-time`) run in **separate OS processes** so peak RAM/VRAM measurements do not contaminate each other.
2. **100% Local Execution:** Every model (`BGE-M3`, `bge-reranker-v2-m3`, `Qwen3`, `Qwen2.5-VL`, `ColQwen2`) runs locally via Ollama or `sentence-transformers` with no external API calls.
3. **One Shared Contract:** Every architecture must emit the exact same structured output per query so the evaluator is completely architecture-agnostic:
   - `retrieved_pages`: ordered Top-20 `(document, page, score, content_type)`
   - `selected_evidence`: Top-5 chunks/images passed to the generator
   - `evidence_status`: `grounded` or `not_covered`
   - `answer_text`: final validated text (after buffering and citation stripping)
   - `citations`: validated `(document, page)` list
   - `timings_ms`: breakdown of `retrieve_ms`, `rerank_ms`, `vlm_ms`, `llm_ms`, `total_ms`

---

## 4. Real Financial PDF & Frozen Question Set Design

### 4.1 Real Financial PDF Selection Criteria
A single toy PDF is not enough to stress-test financial RAG. Select **1–3 real English annual reports / financial statements** (e.g., 10-K + investor presentation + scanned financial statement) that explicitly contain all 4 financial document challenges:
1. **Digital Narrative Prose:** MD&A explanations, risk factors, accounting policy notes.
2. **Dense Multi-Column Financial Tables:** Income Statement, Balance Sheet, Cash Flow Statement with comma-formatted numbers (`4,200`), accounting negatives in parentheses (`(1,240)`), footnotes, and scale headers (`in millions` / `in thousands`).
3. **Visual Charts & Graphs:** Revenue trend bars, segment breakdown pies, margin charts where numbers appear inside graphics.
4. **Scanned / Low-Text Pages:** Pages with no text layer or degraded scan quality requiring OCR or visual reading.

### 4.2 Frozen Question Set Structure (30–35 Questions)
Aligned directly with [PLAN.md §Open decisions resolved](../PLAN.md#1-evaluation-targets):

| Question Category | Target Count | What It Stress-Tests | Example |
| :--- | :---: | :--- | :--- |
| **1. Figure Lookup** | 8 | Exact numerical extraction, table row/column alignment, accounting negatives `(1,240)` | *"What was total revenue in FY2024?"* |
| **2. Explanation** | 7 | Narrative retrieval, financial synonyms (`revenue` vs `net sales`), multi-sentence synthesis | *"Why did operating margin decline in FY2024?"* |
| **3. Cross-Period Comparison** | 7 | Multi-year column alignment, avoiding wrong-year confusion (`FY2023` vs `FY2024`) | *"How did net income change from FY2023 to FY2024?"* |
| **4. Calculation** | 8 | Retrieving all required inputs, accurate arithmetic with units & period shown | *"What was the YoY revenue growth rate from FY2023 to FY2024?"* |
| **5. Out-of-Scope & Traps** | 5 | Two-gate strict grounding (`MIN_RELEVANCE_SCORE` + LLM `NOT_COVERED`) on missing entities, future forecasts, and wrong-year traps | *"What is the projected FY2026 revenue?"* / *"What was Tesla's revenue?"* |

> **Visual Coverage Rule (from [PLAN.md](../PLAN.md)):** At least **8 of the 30 answerable questions** must require reading a **table, chart, or scanned figure**, so Arch C's visual routing path is genuinely exercised.

### 4.3 Ground-Truth JSON Schema (Per Question)
```json
{
  "id": "Q01",
  "category": "figure_lookup",
  "evidence_modality": "complex_table",
  "is_answerable": true,
  "query": "What was Company X's net loss in FY2024?",
  "gold_document": "CompanyX_FY2024_10K.pdf",
  "gold_pages": [42],
  "gold_answer": {
    "value": -1240,
    "currency": "USD",
    "unit": "millions",
    "period": "FY2024",
    "raw_text_form": "(1,240)"
  }
}
```

---

## 5. Scientific Controls & Reproducibility Rules

To ensure differences in results come from the **architecture** and not random noise:

1. **Freeze the Dataset First:** Lock the PDFs and `questions.json` (git commit hash recorded in every result file) before running any architecture.
2. **Freeze Generation Settings:** Use identical `temperature = 0.0`, `think = false` (for Qwen3), fixed `num_ctx` (e.g., `4096` on laptop, `8192` on server), and the same evidence-only system prompt across Arch A, B, C, and O.
3. **Separate Cold Start from Warm Latency:**
   - Record **Model Load Time** once on startup.
   - Run 1 warm-up query (discarded), then measure **Avg and P95 latency** across all test queries.
4. **Hardware Tier Tagging:** Record exact CPU, RAM, GPU, VRAM, OS, Ollama version, and quantization (`Q4_K_M`, `fp16`, `4-bit NF4`) in every run's JSON metadata.
5. **No Data Leakage:** Never tune prompts or chunk sizes on individual test questions after viewing failures; keep any prompt/tokenizer adjustments general and document them in a decision log.

---

## 6. Metrics & Prototype 1 Pass Thresholds

Every architecture is graded across **3 pillars**:

### Pillar 1 — Retrieval Quality (Stage 1 & Stage 2)
| Metric | Definition | Prototype 1 Target |
| :--- | :--- | :---: |
| **Hit@1** | % of answerable queries where a gold page is ranked #1 | Diagnostic |
| **Recall@5** | % of answerable queries where a gold page is in the Top-5 context sent to the LLM | **`≥ 0.80`** |
| **Recall@20** | % of answerable queries where a gold page enters the Top-20 reranker shortlist | Diagnostic |
| **MRR@10** | Mean Reciprocal Rank of the first gold page | Diagnostic |

### Pillar 2 — End-to-End Grounded Financial QA Quality
| Metric | Definition | Prototype 1 Target |
| :--- | :--- | :---: |
| **Answer Correctness** | Binary manual/rubric score (`correct` / `incorrect`) on the 30 answerable questions | **`≥ 0.70`** |
| **Numerical Accuracy** | Exact **value + currency + unit + reporting period** all correct (including calculations showing inputs) | **`≥ 0.70`** |
| **Citation Accuracy** | Fraction of returned citations pointing to the correct `(document, page)` | **`≥ 0.90`** |
| **OOS Refusal Rate** | % of unanswerable/trap questions correctly returning `not_covered` | **`≥ 0.80`** *(target)* |
| **False Refusal Rate** | % of answerable questions wrongly blocked as `not_covered` | **`≤ 0.10`** *(target)* |

### Pillar 3 — Local On-Premise Systems Performance
| Metric | Definition | Prototype 1 Target |
| :--- | :--- | :---: |
| **Index Time** | Total wall-clock time to parse, OCR, chunk, embed, and store the corpus | Recorded (worker budget) |
| **Index Disk Size** | Total storage footprint (DB index + rendered page PNGs + crops) | Recorded |
| **Peak RAM / VRAM** | Measured separately for **Ingestion** and **Query** via OS process monitoring | Fits target hardware tier |
| **P95 Query Latency** | 95th-percentile end-to-end time (single user, text-only question) | **`≤ 15 s`** |
| **Visual Query Latency** | Avg & P95 end-to-end time when VLM routing triggers | Recorded |

---

## 7. Failure Attribution Taxonomy (Mandatory Post-Run Audit)

For every wrong answer across Arch A, B, C, and D, classify the root cause into **exactly one primary failure bucket** (comparing against **Arch O — Oracle**):

| Failure Bucket | How to Identify It | Typical Fix |
| :--- | :--- | :--- |
| **1. Parse / OCR Miss** | Gold text/number is missing or garbled in extracted output | Switch to `Docling + Tesseract OCR` or fix table extraction |
| **2. Chunking / Table Split** | Number is extracted, but detached from its row label, column year, or unit header (`in millions`) | Repeat table headers + prepend contextual metadata header |
| **3. Retrieval / Ranking Miss** | Gold chunk exists cleanly, but is not in Top-5 (check if it was in Top-20) | Tune Hybrid RRF, financial tokenization, or reranker `max_length` |
| **4. Visual Reading Error** | Correct chart/scan page was retrieved, but VLM misread the value/axis/column | Crop region at higher resolution (`≥ 1024 px`) instead of shrinking full page |
| **5. LLM Grounding / Math / Citation Error** | **Arch O (Oracle)** also fails when given the exact gold chunk | Tighten system prompt, enforce step-by-step arithmetic, or upgrade `4B → 8B` LLM |

---

## 8. Step-by-Step Execution Protocol

1. **Freeze Corpus & Questions:** Confirm the real financial PDF(s) and 30–35 labeled questions (`questions.json`) with verified gold pages and numerical ground truth.
2. **Run Arch O (Oracle) First:** Measure the ceiling of `Qwen3` (and `Qwen2.5-VL` on visual crops) when given perfect evidence. If Oracle fails on a question, fix the prompt or note model limits *before* blaming retrieval.
3. **Run Arch A (Naive Baseline):** Record baseline retrieval, QA accuracy, citation accuracy, and latency.
4. **Run Arch B (Hybrid + OCR + Rerank):** Measure the lift from OCR + contextual chunking + Hybrid RRF + `bge-reranker-v2-m3` + `MIN_RELEVANCE_SCORE`.
5. **Run Arch C (Selective Multimodal Hybrid):** Measure the incremental lift on charts/tables/scans and the exact latency/VRAM cost of selective VLM routing.
6. **Compare Against Arch D (Vision-First Reference):** Place Story 3's `ColQwen2` results side-by-side to justify the final architecture choice.
7. **Complete Failure Attribution & Sign Off:** Fill in the Master Scorecard below, tag every failure with its bucket (§7), and lock the final architecture parameters in `.env.example` and `docs/model-comparison.md`.

---

## 9. Master Benchmark Scorecard Template

| Metric | Target | Arch A *(Naive Dense)* | Arch B *(Hybrid+OCR+Rerank)* | Arch C *(Selective Multimodal)* | Arch D *(Vision-First Ref)* | Arch O *(Oracle Ceiling)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Retrieval Recall@5** | `≥ 0.80` | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | `1.00` |
| **Retrieval MRR@10** | — | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | `1.00` |
| **Answer Correctness (30 Qs)** | `≥ 0.70` | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **Numerical Accuracy** | `≥ 0.70` | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **Citation Accuracy** | `≥ 0.90` | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **OOS Refusal Rate** | `≥ 0.80` | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **False Refusal Rate** | `≤ 0.10` | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **Index Time** | — | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | — |
| **Index Disk Size** | — | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | — |
| **Peak RAM / VRAM (Query)** | Fits tier | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **P95 Latency (Text Qs)** | `≤ 15 s` | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **Avg Latency (Visual Qs)** | — | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
