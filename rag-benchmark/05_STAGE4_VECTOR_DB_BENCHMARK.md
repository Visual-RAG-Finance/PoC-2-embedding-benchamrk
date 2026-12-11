# Stage 4 Benchmark Guide — Vector & Keyword Database

**Project:** Finance Visual Document RAG Assistant (Group 24 — Capstone I/II)  
**Parent Architecture:** [01_ADVANCED_RAG_COMPONENT_BENCHMARK.md](01_ADVANCED_RAG_COMPONENT_BENCHMARK.md)  
**Previous Stage:** [04_STAGE3_EMBEDDING_MODELS_BENCHMARK.md](04_STAGE3_EMBEDDING_MODELS_BENCHMARK.md)  
**Scope:** Benchmarking local vector + keyword storage engines to verify that production **PostgreSQL 17 + `pgvector` (HNSW) + `GIN tsvector`** achieves near-exact recall parity while enforcing **SQL RBAC & collection scoping**.

---

## 1. Why Benchmark the Vector Database?

Our architecture in [TECH_STACK.md](../TECH_STACK.md) and [DATABASE.md](../diagrams/DATABASE.md) uses **PostgreSQL 17 + `pgvector`** as a single database for users, document permissions, collections, chunks, vectors, and full-text search. This stage must prove three things:
1. **Approximate Nearest Neighbor (HNSW) Parity:** `pgvector` HNSW returns **`≥ 99%`** of the exact cosine Top-20 results produced by brute-force `numpy`.
2. **Filtered Search Reliability:** Applying SQL `WHERE` filters (`status = 'ready'`, `document_access` RBAC grants, optional `collection_id`) does not degrade recall or latency (no under-filled Top-K from post-filtering).
3. **Compact On-Premise Storage:** Disk footprint stays lightweight compared to visual-index alternatives (`ColQwen2`).

---

## 2. How Stage 4 Fits in the Pipeline

```mermaid
flowchart LR
    S3["Stage 2 + 3 Outputs<br/>Locked Chunks + L2 Vectors"] --> ST["Stage 4: Swappable Store<br/>D0 NumPy Exact · D1 SQLite (sqlite-vec + FTS5) · D2 PostgreSQL 17 (pgvector HNSW + GIN)"]
    ST --> RBAC["SQL Pre-Filter Check<br/>ready + document_access + collection_id"]
    RBAC --> OUT["Top-20 Dense + Top-20 Keyword<br/>(Latency · Parity · Disk MB)"]
    OUT --> NEXT["Ready for Stage 5:<br/>Retrieval & Reranking"]
```

---

## 3. Storage Candidates to Benchmark (`D0` – `D2`)

Freeze **Stage 1–3 (Chunks + Embeddings)** and **Stage 5 (Identical Top-20 Dense & Keyword queries)**. Swap **only** the store:

| ID | Store Engine | Vector Index | Keyword Index | RBAC / Collection Support | Benchmark Role |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **D0** | **`numpy`** *(In-memory)* | Exact brute-force dot product | In-memory `rank_bm25` | Python filter only | **Mathematical ground-truth baseline** (`100%` exact cosine recall). |
| **D1** | **`SQLite`** *(`sqlite-vec` + `FTS5`)* | `vec0` brute-force L2/cosine | Native `FTS5` BM25 | Basic SQL `WHERE` | **Zero-Docker local baseline** (single `.db` file; used in Story 2 PoC: `6.03 MB`). |
| **D2** | **`PostgreSQL 17 + pgvector`** | **HNSW** (`vector_cosine_ops`, `m=16`, `ef_construction=64`) | **GIN `tsvector`** (`english` / `simple`) | **Full SQL RBAC + `collections` + cascading deletes** | **Target production database** ([DATABASE.md](../diagrams/DATABASE.md)). |

---

## 4. Specific Tests to Run on `PostgreSQL + pgvector` (`D2`)

1. **HNSW Recall Parity Check:** Compare `D2` Top-20 chunk IDs against `D0` (`numpy` exact) across all queries (`overlap@20 = |D2 ∩ D0| / 20`, target **`≥ 99%`**).
2. **HNSW `ef_search` Tuning:** Test default `hnsw.ef_search = 40` vs. `100` (and `pgvector` iterative index scans if using filtered `WHERE` clauses on restricted collections).
3. **RBAC & Collection Pre-Filtering Test:**
   - Verify a user **without** a grant to a restricted document gets **0 chunks** from that document in *both* vector and FTS branches (non-negotiable rule in `AGENTS.md`).
   - Verify scoped queries (`collection_id = Finance`) still return a full Top-20 (when ≥ 20 chunks exist) without HNSW post-filter starvation.
4. **PostgreSQL FTS Tokenization Audit (`ts_debug`):** Inspect `ts_debug('english', '4,200 (1,240) 10-K FY2024')` vs. `ts_debug('simple', ...)` to confirm how Postgres indexes financial tokens.

---

## 5. Metrics to Measure

| Category | Metric | Target |
| :--- | :--- | :---: |
| **Accuracy Parity** | **Top-20 Recall Parity vs. `numpy` (`D0`)** | **`≥ 99.0%`** |
| **Filtered Correctness** | **RBAC Leakage Rate** (restricted chunks returned to unauthorized user) | **`0.0%` (strict)** |
| **Index Efficiency** | **Bulk Insert + Index Build Time (s)** | Low (worker budget) |
| **Storage Efficiency** | **Total Disk Size (MB)** (table + HNSW + GIN indexes) | Lightweight |
| **Query Speed** | **Avg & P95 Vector Search Latency (ms)** + **FTS Latency (ms)** (unfiltered & RBAC-filtered) | **`< 50 ms`** |

---

## 6. Stage 4 Comparison Scorecard Template

| Metric | `D0` `numpy` (Exact) | `D1` `SQLite` (`sqlite-vec` + `FTS5`) | `D2a` `PostgreSQL` (HNSW `ef=40`) | `D2b` `PostgreSQL` (HNSW `ef=100` + RBAC Filter) | Target |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Top-20 Recall Parity vs. `D0`** | `100.0%` | *[TBD]* | *[TBD]* | *[TBD]* | **`≥ 99.0%`** |
| **RBAC Unauthorized Leakage** | N/A | N/A | `0%` | `0%` | **`0%`** |
| **Index Build Time (s)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Low |
| **Disk Footprint (MB)** | RAM only | *[TBD]* | *[TBD]* | *[TBD]* | Compact |
| **Avg Vector Query (ms)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | `< 50 ms` |
| **P95 Vector Query (ms)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | `< 50 ms` |
| **Avg Keyword/FTS Query (ms)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | `< 20 ms` |
| **Downstream `Recall@5`** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Parity with `D0` |

---

## 7. Decision Criteria to Lock Stage 4

Lock `PostgreSQL 17 + pgvector (HNSW) + GIN tsvector` when:
1. HNSW Top-20 parity is **`≥ 99%`** against exact `numpy` on both unfiltered and collection/RBAC-filtered queries.
2. Vector + FTS query latency stays **`< 50 ms`** P95.
3. Unauthorized-access tests pass with **`0%`** leakage across both retrieval branches.
