# Modular RAG Benchmark Architecture & Overview

**Project:** Finance Visual Document RAG Assistant (Group 24 Capstone)  
**Purpose:** Visual architecture diagram and plain-language overview of our 5-stage modular RAG benchmark pipeline, designed so advisors and teammates can see *how* all 5 benchmarks connect and *why* each stage is isolated.

> **Scope Note:** All PoC benchmarks run over 6 public 2024 Annual Reports (`NVIDIA`, `Alphabet`, `Amazon`, `Apple`, `Microsoft`, `Walmart`). **SQL RBAC (document ownership, visibility, user/group grants, and collection scoping) is deferred to the backend build.**

---

## 1. End-to-End Modular Benchmark Architecture

```mermaid
flowchart TB
    subgraph FrozenInputs["Frozen Inputs (Identical Across All Experiments)"]
        PDF["6 Public 2024 Annual Reports<br/>(data/raw_pdfs/)"] --> EXT["Extracted Page Text + Tables<br/>(data/extracted/*.json)"]
        QSET["Frozen 5-Bucket Query Set<br/>(data/test_queries.json · 20–50 Qs)"]
    end

    subgraph OfflinePath["Offline Indexing Path (Profiled Separately: Index-Time RAM/VRAM)"]
        EXT --> CH["1. Swappable Chunker<br/>fixed_v1 · recursive_500t · semantic · page_level"]
        CH --> CACHE_C[("Chunk Cache<br/>data/cache/chunks_*.json")]
        CACHE_C --> EM["2. Swappable Embedder (100% Local)<br/>bge-m3 · bge-small-en · MiniLM · e5-base"]
        EM --> CACHE_E[("Embedding Cache<br/>data/cache/emb_*.npy")]
        CACHE_E --> ST["5. Swappable Vector + Keyword Store<br/>numpy · sqlite (sqlite-vec + FTS5) · pgvector (PG17 HNSW)"]
    end

    subgraph OnlinePath["Online Retrieval & Reranking Path (Profiled Separately: Query-Time RAM/VRAM)"]
        QSET --> RT["3. Swappable Search Strategy<br/>dense · bm25_std · bm25_fin · hybrid_rrf (k=60) · sql_fts"]
        ST --> RT
        RT -->|"Top-20 Candidates"| RR["4. Swappable Reranker + NOT_COVERED Gate<br/>none · bge-reranker-v2-m3 (max_len=512) · ms-marco-MiniLM"]
        RR -->|"Top-5 Evidence"| EVAL["Deterministic Evaluator & Profiler<br/>Recall@1/5/20 · MRR@10 · Co@1 · Zero% · Latency · RAM/VRAM"]
    end

    subgraph OptionalGen["Optional Stage 6: End-to-End Generation Audit"]
        RR -.->|"Top-5 vs. Oracle Context"| LLM["Local Ollama qwen3:8b<br/>(temperature=0.0, think=false)"]
        LLM -.->|"Answer, Citation & NOT_COVERED Check"| EVAL
    end

    EVAL --> REP["Published Reports<br/>results/*.json · retrieval-findings.md"]
```

---

## 2. How the 5 Controlled Ablations Run (One Variable at a Time)

To guarantee scientific validity for our Capstone defense, we **freeze 4 stages and swap only 1 stage per benchmark**:

```mermaid
flowchart LR
    B1["Benchmark 1<br/>Chunking<br/>(fixed · recursive · semantic · page)"] -->|"Lock best chunker"| B2["Benchmark 2<br/>Embeddings<br/>(bge-m3 · bge-small · MiniLM)"]
    B2 -->|"Lock best embedder"| B3["Benchmark 3<br/>Search & Tokens<br/>(dense · bm25_std · bm25_fin · hybrid)"]
    B3 -->|"Lock Hybrid RRF Top-20"| B4["Benchmark 4<br/>Reranker & Gate<br/>(none · bge-reranker · MiniLM)"]
    B4 -->|"Lock full retrieval stack"| B5["Benchmark 5<br/>Vector/Keyword Store<br/>(numpy · sqlite · pgvector HNSW)"]
```

---

## 3. Stage-by-Stage Architecture Description

1. **Frozen Data Layer (`data/extracted/` & `data/test_queries.json`):**
   - The 6 annual reports are extracted once so PDF parsing variance never skews chunking or embedding comparisons.
   - The 5-bucket query set (Simple Lookups, Exact Financial Tokens, Financial Synonyms, Period/Multi-Company Traps, and Unanswerable `NOT_COVERED` queries) is frozen before iterating so metric gains are real, not dataset drift.
2. **Stage 1 — Swappable Chunker (`pipeline/chunkers.py`):**
   - Transforms extracted pages into searchable chunks while preserving `(company, document, page, content_type)` metadata.
   - Tests how chunk boundaries, contextual headers (`[Company | Doc | Page | Type]`), and row-split Markdown tables affect both accuracy (`Co@1`, `Recall@5`) and downstream reranker speed.
3. **Stage 2 — Swappable Local Embedder (`pipeline/embedders.py`):**
   - Converts chunks and queries into dense L2-normalized vectors locally (Ollama or `sentence-transformers`), with zero cloud API calls.
   - Artifacts are cached in `data/cache/emb_<chunker>__<embedder>.npy` so changing a retriever or reranker reuses cached vectors in `< 0.1 s`.
4. **Stage 3 — Swappable Search Strategy (`pipeline/retrievers.py`):**
   - Compares standalone semantic search (`dense`), lexical BM25 (`standard` vs. `financial` tokenization for `4,200`, `(4,890)`, `10-K`, `FY2024`), real SQL FTS (`SQLite FTS5` / `PostgreSQL tsvector`), and **Hybrid RRF (`k = 60`)**.
   - Outputs a **Top-20** candidate shortlist per query.
5. **Stage 4 — Swappable Cross-Encoder Reranker & `NOT_COVERED` Gate (`pipeline/rerankers.py`):**
   - Re-scores `[query, chunk]` pairs together to promote Top-20 candidates into the final **Top-5** sent to the LLM.
   - Evaluates Top-1 score separation between answerable and unanswerable queries to scientifically calibrate `MIN_RELEVANCE_SCORE`.
6. **Stage 5 — Swappable Vector & Keyword Store (`pipeline/stores.py`):**
   - Compares exact in-memory `numpy`, zero-Docker single-file `sqlite` (`sqlite-vec` + `FTS5`), and production `pgvector` (PostgreSQL 17 HNSW + GIN `tsvector`) to confirm HNSW recall parity (`≥ 99%` of exact cosine).
7. **Deterministic Evaluator & Isolated Memory Profiler (`pipeline/evaluator.py`):**
   - Computes `Recall@1/5/20`, `MRR@10`, `Co@1`, `Zero-Hit%`, and `Avg/P95` latency automatically with Python scripts (no noisy LLM-as-a-judge required for exact financial values).
   - Runs **index-time embedding** and **query-time reranking** in **separate OS processes** while polling `psutil` RSS RAM and `torch.cuda` peak VRAM (CPU vs. GPU).
8. **Optional Stage 6 — End-to-End Generation & Oracle Audit (`qwen3:8b`):**
   - Compares `qwen3:8b` (`temperature = 0.0`, `think = false`) on **Hybrid+Reranked Top-5** vs. **Oracle Top-5** (gold chunk guaranteed in prompt) to cleanly separate retrieval failures from LLM/prompt failures.

---

## 4. Planned Directory Structure (Non-Destructive)

```text
poc-embedding-models/
├── benchmarks/                       # Advisor & team documentation (this folder)
│   ├── 00_BENCHMARK_ARCHITECTURE.md  # System architecture & overview (this file)
│   ├── 01_chunking_strategies.md
│   ├── 02_embedding_models.md
│   ├── 03_search_strategies.md
│   ├── 04_rerankers.md
│   └── 05_vector_keyword_stores.md
├── data/
│   ├── raw_pdfs/                     # 6 public 2024 annual reports
│   ├── extracted/                    # Frozen extracted page JSONs
│   ├── test_queries.json             # Frozen 5-bucket ground-truth queries
│   └── cache/                        # Auto-cached chunks & embeddings by config key
├── pipeline/                         # Modular swappable stages (to be built)
│   ├── chunkers.py
│   ├── embedders.py
│   ├── stores.py                     # numpy · sqlite · pgvector
│   ├── retrievers.py
│   ├── rerankers.py
│   └── evaluator.py
├── results/                          # JSON logs & auto-generated comparison tables
├── run_experiment.py                 # Unified CLI runner
└── retrieval-findings.md             # Published Scrum report
```

---

## 5. Deep-Dive Benchmark Guides

| # | Benchmark Guide | Focus |
| :-: | :--- | :--- |
| **1** | [01_chunking_strategies.md](01_chunking_strategies.md) | `fixed_v1` vs. `recursive_500t` vs. `semantic` vs. `page_level` |
| **2** | [02_embedding_models.md](02_embedding_models.md) | `BAAI/bge-m3` vs. `bge-small-en-v1.5` vs. `all-MiniLM-L6-v2` vs. `multilingual-e5-base` |
| **3** | [03_search_strategies.md](03_search_strategies.md) | `dense` vs. `bm25_std` vs. `bm25_fin` vs. `hybrid_rrf` vs. `sql_fts` |
| **4** | [04_rerankers.md](04_rerankers.md) | `none` vs. `BAAI/bge-reranker-v2-m3` vs. `ms-marco-MiniLM-L-6-v2` + `MIN_RELEVANCE_SCORE` |
| **5** | [05_vector_keyword_stores.md](05_vector_keyword_stores.md) | `numpy` vs. `sqlite` (`sqlite-vec` + `FTS5`) vs. `pgvector` (PostgreSQL 17 HNSW) |
| **Plan** | [POC_EVALUATION_PLAN.md](../POC_EVALUATION_PLAN.md) | Complete metrics specification, 5-bucket dataset design & master summary template |
