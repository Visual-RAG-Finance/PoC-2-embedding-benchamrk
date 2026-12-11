# Advanced RAG Component-by-Component Benchmark Architecture

**Project:** Finance Visual Document RAG Assistant (Group 24 — Capstone I/II)  
**Goal:** Benchmark every fundamental component of our **local Advanced RAG** pipeline on real financial PDFs using **controlled 1-variable-at-a-time ablations** (freeze 5 stages, swap 1 stage, lock the winner, move to the next stage).  
**Aligned With:** [PLAN.md](../PLAN.md) · [TECH_STACK.md](../TECH_STACK.md) · [LOCAL_RAG_ARCHITECTURE.md](../LOCAL_RAG_ARCHITECTURE.md)

---

## 1. Benchmark Architecture Overview (All 6 Fundamental Stages)

Rather than testing a black-box pipeline once, this architecture isolates **each of the 6 fundamental Advanced RAG components** across the 4 lifecycle phases (*Indexing → Pre-Retrieval → Retrieval → Post-Retrieval & Generation*):

```mermaid
flowchart TB
    subgraph Frozen["Frozen Inputs (Identical Across All 6 Benchmarks)"]
        PDF["Real Financial PDFs<br/>(Digital Prose · Financial Tables · Charts · Scanned Pages)"]
        QSET["Frozen Financial Question Set (30–35 Qs)<br/>(Figure · Explanation · Comparison · Calculation · Visual · Out-of-Scope)"]
    end

    subgraph S1["Stage 1: Data Pre-Processing (Indexing)"]
        P1["PyMuPDF vs. pdfplumber vs. Docling + Tesseract OCR"]
    end

    subgraph S2["Stage 2: Chunking Strategies (Indexing)"]
        P2["Fixed Window vs. Recursive 500t (+Headers/Tables) vs. Semantic vs. Page-Level"]
    end

    subgraph S3["Stage 3: Embedding Models (Indexing + Query)"]
        P3["BGE-M3 vs. bge-small-en-v1.5 vs. MiniLM vs. multilingual-e5-base"]
    end

    subgraph S4["Stage 4: Vector & Keyword Database (Storage)"]
        P4["NumPy Exact (Baseline) vs. SQLite (sqlite-vec + FTS5) vs. PostgreSQL 17 (pgvector HNSW + GIN)"]
    end

    subgraph S5["Stage 5: Retrieval & Post-Retrieval Strategies"]
        P5["Dense vs. BM25/FTS (Std vs. Fin Tokens) vs. Hybrid RRF (k=60) + Reranker + MIN_RELEVANCE_SCORE"]
    end

    subgraph S6["Stage 6: LLM Response & Visual Grounding"]
        P6["Qwen3 4B vs. Qwen3 8B (+ Selective Qwen2.5-VL Crops) + Citation Check + NOT_COVERED Gate"]
    end

    PDF --> S1 --> S2 --> S3 --> S4 --> S5 --> S6
    QSET --> S5
    QSET --> S6
    S6 --> EVAL["Unified Evaluator & Resource Profiler<br/>Accuracy · Numerical · Citations · Refusal · Latency · RAM/VRAM · Disk"]
```

### The Lock-and-Advance Ablation Rule
To keep results scientifically valid and explainable at defense, **change only 1 component per benchmark**:

```mermaid
flowchart LR
    B1["1. Pre-Processing"] -->|"Lock best parser/OCR"| B2["2. Chunking"]
    B2 -->|"Lock best chunker"| B3["3. Embeddings"]
    B3 -->|"Lock best embedder"| B4["4. Vector DB"]
    B4 -->|"Lock best store"| B5["5. Retrieval + Rerank"]
    B5 -->|"Lock best Top-5"| B6["6. LLM Response"]
```

---

## 2. Detailed Component-by-Component Benchmark Design

### Stage 1: Data Pre-Processing (PDF Extraction & OCR)
*Why it matters:* Story 2 proved that if the parser drops a scanned page or scrambles a financial table, no downstream embedding or LLM can recover it.

| Aspect | Specification |
| :--- | :--- |
| **Candidates** | 1. `PyMuPDF` (fast digital text)<br/>2. `pdfplumber` (digital text + Markdown tables)<br/>3. `Docling` (layout-aware reading order + tables + figure boxes)<br/>4. `Docling + Tesseract OCR` (selective OCR on scanned pages only) |
| **Frozen Variables** | Same raw financial PDFs (must include digital text, multi-column tables, and scanned pages). |
| **Primary Metrics** | **Numeric Preservation Rate** (% of gold figures like `4,200` and `(1,240)` intact in extracted text), **Table Row/Column Integrity**, **Scanned-Page Coverage %**, **Parse Time (s/page)**, **Peak CPU RAM**. |
| **Expected Winner** | `Docling + Tesseract OCR` (selective OCR on scanned pages via PyMuPDF text-layer check). |

---

### Stage 2: Chunking Strategies
*Why it matters:* Financial tables lose meaning if rows are detached from column headers, units (`in millions`), or company names.

| Aspect | Specification |
| :--- | :--- |
| **Candidates** | 1. `fixed_v1` (1,000-char window, 150 overlap, no headers)<br/>2. `recursive_500t` (~500 tokens, 15% overlap, `[Company \| Doc \| Page \| Type]` header, header-repeating table splits)<br/>3. `semantic` (sentence-similarity splitting)<br/>4. `page_level` (1 full page = 1 chunk with contextual header) |
| **Frozen Variables** | Locked Stage 1 parser output, fixed embedder (`BGE-M3` or fast `st_bge_small` proxy), fixed retriever (`hybrid_rrf`), no reranker. |
| **Primary Metrics** | **Recall@5**, **Recall@20**, **MRR@10**, **Co@1** (correct company/document at Rank #1), **Chunk Count**, **Max Chunk Length** (impacts reranker speed). |
| **Expected Winner** | `recursive_500t` with contextual headers and header-repeating table splits (already validated in Story 2: `85%–100%` `Co@1`, compact chunk count). |

---

### Stage 3: Embedding Models (100% Local)
*Why it matters:* Must balance English financial precision, Phase 2 Khmer readiness, memory footprint, and CPU/GPU throughput.

| Aspect | Specification |
| :--- | :--- |
| **Candidates** | 1. `BAAI/bge-m3` (1024-dim, 8192 tokens, multilingual — Phase 2 Khmer ready)<br/>2. `BAAI/bge-small-en-v1.5` (384-dim, 512 tokens, English-only fast baseline)<br/>3. `all-MiniLM-L6-v2` (384-dim, 256 tokens, lightweight baseline)<br/>4. `intfloat/multilingual-e5-base` (768-dim, 512 tokens, multilingual alternative) |
| **Frozen Variables** | Locked Stage 1 + Stage 2 chunks, exact cosine search (`numpy`), standalone `dense` retrieval. |
| **Primary Metrics** | **Recall@5 / Recall@20**, **MRR@10** (especially on **Synonyms** vs. **Exact Figures**), **Index Throughput (chunks/sec)**, **Query Embed Latency (ms)**, **Peak RAM/VRAM**, **Vector Memory (MB)**. |
| **Expected Winner** | `BAAI/bge-m3` for production (multilingual + 8192-token tables); `bge-small-en-v1.5` as fast CPU dev benchmark baseline. |

---

### Stage 4: Vector & Keyword Database (Storage & Indexing)
*Why it matters:* Must confirm that production approximate search (`pgvector` HNSW) matches exact cosine recall while supporting SQL access control (`document_access`, `collections`) and keyword search in one database.

| Aspect | Specification |
| :--- | :--- |
| **Candidates** | 1. `numpy` (in-memory brute-force exact cosine — mathematical ground-truth baseline)<br/>2. `SQLite` (`sqlite-vec` + `FTS5` — single-file local benchmark baseline)<br/>3. `PostgreSQL 17 + pgvector` (`HNSW` index + `GIN tsvector` + SQL `WHERE` pre-filter — production target) |
| **Frozen Variables** | Locked Stage 1–3 chunks and embeddings, identical Top-20 query set. |
| **Primary Metrics** | **Recall Parity vs. Exact NumPy** (target `≥ 99%`), **Index Build Time (s)**, **Disk Footprint (MB)**, **Avg & P95 Query Latency (ms)**, **Filtered-Query Latency** (with SQL RBAC + collection `WHERE` clause). |
| **Expected Winner** | `PostgreSQL 17 + pgvector (HNSW) + GIN tsvector` (single database for vectors, FTS, RBAC, and cascading deletes). |

---

### Stage 5: Retrieval & Post-Retrieval Strategies
*Why it matters:* Covers **Pre-Retrieval** (query/token normalization), **Retrieval** (dense vs. lexical vs. hybrid), and **Post-Retrieval** (cross-encoder reranking + confidence gating).

| Aspect | Specification |
| :--- | :--- |
| **Candidates** | **Stage 5a — First-Stage Retrieval (Top-20):**<br/>1. Standalone `Dense` (`BGE-M3`)<br/>2. Standalone `BM25 / Postgres FTS` (Standard tokenizer)<br/>3. Standalone `BM25 / Postgres FTS` (Financial tokenizer: `4,200`, `(1,240)`, `10-K`, `FY2024`)<br/>4. `Hybrid RRF (k=60)` (Dense Top-20 + Keyword Top-20)<br/><br/>**Stage 5b — Post-Retrieval Reranking & Gating (Top-20 → Top-5):**<br/>1. `None` (raw RRF Top-5)<br/>2. `ms-marco-MiniLM-L-6-v2` (fast CPU cross-encoder)<br/>3. `BAAI/bge-reranker-v2-m3` (`max_length=512`, single-sigmoid) + `MIN_RELEVANCE_SCORE` sweep (`0.20`–`0.60`) |
| **Frozen Variables** | Locked Stage 1–4 index and corpus. |
| **Primary Metrics** | **Hit@1**, **Recall@5 (`≥ 0.80`)**, **Recall@20**, **MRR@10**, **Zero-Hit Rate (%)**, **OOS Refusal Rate** vs. **False Refusal Rate** at threshold, **Rerank Latency (CPU vs. GPU `fp16`)**. |
| **Expected Winner** | `Hybrid RRF (k=60)` + `bge-reranker-v2-m3` (`fp16` on GPU) + calibrated `MIN_RELEVANCE_SCORE` (`0.30–0.40`). |

---

### Stage 6: LLM Response, Visual Reading & Grounding
*Why it matters:* Even with `100%` Recall@5, the final system can still fail on unit/period extraction, arithmetic, chart reading, hallucinated citations, or wrong-year refusal.

| Aspect | Specification |
| :--- | :--- |
| **Candidates** | **Text Answer LLMs (Ollama, `temp=0.0`, `think=false`):**<br/>1. `qwen3:4b` (laptop Tier B)<br/>2. `qwen3:8b` (server default)<br/>3. `qwen3-vl:4b / 8b` (single-model multimodal option)<br/><br/>**Visual Routing (on Chart/Table/Scan Top-5 hits):**<br/>- Text-only vs. Selective `qwen2.5vl:3b / 7b` on cropped region (`≤ 1024 px`)<br/><br/>**Diagnostic Control:**<br/>- **Oracle Top-5** (gold chunk forced into prompt) vs. **Retrieved Top-5** (end-to-end) |
| **Frozen Variables** | Locked Stage 1–5 Top-5 context, identical evidence-only system prompt, chunk-ID citation validator, buffered SSE delivery. |
| **Primary Metrics** | **Answer Correctness (`≥ 0.70`)**, **Numerical Accuracy (`≥ 0.70` — value + currency + unit + period)**, **Citation Accuracy (`≥ 0.90` — valid `(doc, page)`)**, **Dropped/Hallucinated Citation Rate**, **Stage-2 `NOT_COVERED` Refusal Rate** (year/forecast traps), **Time-to-First-Token / Total Latency (`P95 ≤ 15 s` text)**, **Peak VRAM**. |
| **Expected Winner** | `qwen3:8b` + selective `qwen2.5vl:7b` on company GPU server (`qwen3:4b` + `qwen2.5vl:3b` on 4 GB laptops). |

---

## 3. Unified Metrics Matrix (Which Metric Audits Which Stage)

| Metric | Stage 1 (Pre-Proc) | Stage 2 (Chunking) | Stage 3 (Embed) | Stage 4 (Vector DB) | Stage 5 (Retrieval) | Stage 6 (LLM) | Prototype 1 Target |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Numeric & Scan Preservation | ✅ | | | | | | `≥ 95%` |
| `Recall@5` / `Recall@20` | | ✅ | ✅ | ✅ (parity) | ✅ | | **`≥ 0.80`** (`R@5`) |
| `Hit@1` / `MRR@10` / `Co@1` | | ✅ | ✅ | | ✅ | | Diagnostic |
| Answer Correctness | | | | | | ✅ | **`≥ 0.70`** |
| Numerical Accuracy (val+unit+period) | | | | | | ✅ | **`≥ 0.70`** |
| Citation Accuracy `(doc, page)` | | | | | | ✅ | **`≥ 0.90`** |
| OOS Refusal / False Refusal | | | | | ✅ (Gate 1) | ✅ (Gate 2) | `≥ 0.80` / `≤ 0.10` |
| Latency (`Avg` / `P95`) | ✅ | | ✅ | ✅ | ✅ | ✅ | **`≤ 15 s`** (`P95`) |
| Peak RAM / VRAM & Disk | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | Fits target tier |

---

## 4. What Story 2 Already Covered vs. What Remains

| Stage | Status | Completed Evidence | Remaining Work |
| :--- | :---: | :--- | :--- |
| **1. Data Pre-Processing** | Partial | `pdfplumber` tested (proved OCR gap on scans) | Benchmark `Docling + Tesseract OCR` on the same scanned/table pages |
| **2. Chunking Strategies** | Done (PoC) | `fixed_v1` vs. `recursive_500t` validated | Finish `semantic` & `page_level` comparison on locked parser |
| **3. Embedding Models** | Done (PoC) | `BGE-M3` vs. `bge-small-en-v1.5` profiled | Add `multilingual-e5-base` / GPU `fp16` timing |
| **4. Vector & Keyword DB** | Partial | `numpy` & `SQLite (sqlite-vec + FTS5)` tested | Benchmark `PostgreSQL 17 + pgvector (HNSW) + GIN` with SQL RBAC filter |
| **5. Retrieval & Reranking** | Done (PoC) | Dense vs. BM25 (std/fin) vs. Hybrid RRF + `bge-reranker-v2-m3` | Re-run with fixed single-sigmoid `MIN_RELEVANCE_SCORE` + GPU `fp16` rerank |
| **6. LLM Response & Visual** | **Next Priority** | Prompt rules defined; Story 3 tested `qwen2.5vl:3b` full-page | Run `Qwen3 4B/8B` + selective `Qwen2.5-VL` crops + Oracle audit on 30–35 Qs |

---

## 5. Master Component Decision Summary Template

Fill this table as each stage locks in its winner for the Capstone defense:

| Stage | Winning Choice | Runner-Up | Key Quantitative Proof | Trade-Off / Hardware Note |
| :--- | :--- | :--- | :--- | :--- |
| **1. Data Pre-Processing** | *[TBD]* | *[TBD]* | *[e.g., Scan coverage 25% → 100%]* | *[CPU worker time/page]* |
| **2. Chunking Strategy** | *[TBD]* | *[TBD]* | *[e.g., Co@1 +15%, R@5 +10%]* | *[Max chunk length vs. rerank speed]* |
| **3. Embedding Model** | *[TBD]* | *[TBD]* | *[e.g., Synonym R@5, Khmer ready]* | *[CPU vs. GPU embed throughput]* |
| **4. Vector Database** | *[TBD]* | *[TBD]* | *[e.g., ≥99% HNSW parity, SQL RBAC]* | *[Disk MB & filtered P95 ms]* |
| **5. Retrieval + Rerank** | *[TBD]* | *[TBD]* | *[e.g., Hybrid+Rerank R@5, OOS gate]* | *[GPU fp16 needed for <1s rerank]* |
| **6. LLM + Visual QA** | *[TBD]* | *[TBD]* | *[e.g., Num Acc, Citation Acc, P95 s]* | *[4B/3B laptop vs. 8B/7B server]* |
