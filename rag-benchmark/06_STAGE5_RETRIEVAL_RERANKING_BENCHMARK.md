# Stage 5 Benchmark Guide — Pre-Retrieval, Retrieval & Reranking

**Project:** Finance Visual Document RAG Assistant (Group 24 — Capstone I/II)  
**Parent Architecture:** [01_ADVANCED_RAG_COMPONENT_BENCHMARK.md](01_ADVANCED_RAG_COMPONENT_BENCHMARK.md)  
**Previous Stage:** [05_STAGE4_VECTOR_DB_BENCHMARK.md](05_STAGE4_VECTOR_DB_BENCHMARK.md)  
**Scope:** Benchmarking **minimal Pre-Retrieval**, **Stage-1 Retrieval** (Dense vs. Keyword vs. Hybrid RRF), and **Post-Retrieval** (Cross-Encoder Reranking + `MIN_RELEVANCE_SCORE` out-of-scope gate).

---

## 1. Why This Stage Matters Most for Financial Accuracy

Financial questions mix **exact tokens** (`4,200`, `(1,240)`, `10-K`, `FY2024`, `Note 12`) with **conceptual synonyms** (*revenue ↔ net sales*, *profit ↔ net income*, *equipment spending ↔ CapEx*). Neither dense search nor keyword search wins alone:
- **Dense (`BGE-M3`)** wins on synonyms and natural phrasing, but blurs exact numbers and adjacent years.
- **Keyword (`BM25 / Postgres FTS`)** wins on exact codes and rare numbers (if tokenized properly), but fails on synonyms.
- **Hybrid RRF + Cross-Encoder Reranking** combines both shortlists (Top-20 → Top-5) and produces a calibrated relevance score for **Gate 1 (`MIN_RELEVANCE_SCORE`)** to block out-of-scope questions before calling the LLM.

---

## 2. How Stage 5 Fits in the Pipeline

```mermaid
flowchart LR
    Q["User Question"] --> PRE["5a. Minimal Pre-Retrieval<br/>SQL RBAC + Collection Scope<br/>Financial Token Normalization<br/>(Conditional Follow-Up Rewrite on Turn 2+)"]
    PRE --> DEN["Dense Search (pgvector)<br/>Top-20"]
    PRE --> LEX["Keyword Search (FTS / BM25)<br/>Top-20"]
    DEN --> RRF["5b. Hybrid Merge<br/>Reciprocal Rank Fusion (k=60)<br/>Top-20 Candidates"]
    LEX --> RRF
    RRF --> RR["5c. Cross-Encoder Reranker<br/>bge-reranker-v2-m3 (Top-20 → Top-5)"]
    RR --> GATE{"Top-1 Score ≥<br/>MIN_RELEVANCE_SCORE?"}
    GATE -->|Yes| NEXT["Ready for Stage 6:<br/>LLM & Visual Generation"]
    GATE -->|No| OOS["Block LLM → NOT_COVERED<br/>+ 3 Closest Document Summaries"]
```

---

## 3. Minimal Pre-Retrieval Policy (Prototype 1)

| Technique | Included? | Rule |
| :--- | :---: | :--- |
| **SQL RBAC & Collection Scoping** | **Yes (Required)** | Always enforced inside SQL `WHERE` for both dense and keyword branches. |
| **Deterministic Financial Tokenization** | **Yes (Required)** | Preserve `4,200 → 4200`, `(1,240) → neg_1240`, `10-K → 10-k` (`< 1 ms`). Avoid naive `"FY2024 → fiscal"` expansion (dilutes BM25). |
| **Conditional Follow-Up Rewriting** | **Yes (Turn 2+ only)** | Rewrite only when conversation history exists (*"What about 2023?"*); **skip on Turn 1** and keep original query alongside rewrite. |
| **LLM Multi-Query Expansion (3–4 queries)** | **No (Skipped)** | Too slow locally (breaks `P95 ≤ 15 s`); `BGE-M3` already covers synonyms. |
| **LLM Query Decomposition** | **Optional (M4 Stretch)** | Benchmark only if single-query retrieval misses one side of cross-period comparisons. |

---

## 4. Retrieval & Reranking Candidates to Benchmark

Freeze **Stages 1–4** (locked clean chunks, `BGE-M3` embeddings, locked DB). Run two clean sub-benchmarks:

### Sub-Benchmark 5A — First-Stage Retrieval (Top-20)
| ID | Strategy | What It Tests |
| :---: | :--- | :--- |
| **R0** | **Standalone Dense (`BGE-M3`)** | Pure semantic baseline (strong on synonyms, weak on exact figures). |
| **R1** | **Standalone Keyword (`Standard` tokenizer)** | Pure lexical baseline (`[a-z0-9]+` / Postgres default `english`). |
| **R2** | **Standalone Keyword (`Financial` tokenizer)** | Isolates the exact lift on `4,200`, `(1,240)`, `10-K`, `FY2024`. |
| **R3** | **Hybrid RRF (`k = 60`)** | Merges `R0` Top-20 + `R2` Top-20 without needing score normalization. |

### Sub-Benchmark 5B — Post-Retrieval Reranking & Gate (Top-20 → Top-5)
| ID | Reranker | Precision / Max Length | Hardware Note |
| :---: | :--- | :--- | :--- |
| **K0** | **None** *(raw RRF Top-5)* | — | Zero latency baseline. |
| **K1** | **`ms-marco-MiniLM-L-6-v2`** | `fp32`, `max_len=512` | Fast CPU-friendly English baseline (`< 1 s` on CPU). |
| **K2** | **`BAAI/bge-reranker-v2-m3`** *(single-sigmoid)* | `fp32` (CPU) / `fp16` (GPU), `max_len=512` | **Production candidate** (multilingual Khmer ready; needs GPU `fp16` for `< 1 s`). |

### Sub-Benchmark 5C — `MIN_RELEVANCE_SCORE` Calibration Sweep
Sweep threshold `τ ∈ {0.20, 0.25, 0.30, 0.35, 0.40, 0.50}` on **native single-sigmoid `[0.0, 1.0]`** `bge-reranker-v2-m3` scores across answerable (`Q01–Q30`) vs. out-of-scope (`OOS`) queries to maximize **OOS Refusal Rate** while keeping **False Refusal Rate `≤ 10%`**.

---

## 5. Stage 5 Comparison Scorecard Templates

### 5.1 First-Stage Retrieval (`R0` – `R3`)
| Metric | `R0` Dense (`BGE-M3`) | `R1` Keyword (Std) | `R2` Keyword (Fin) | `R3` Hybrid RRF (`k=60`) | Target |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hit@1** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Highest |
| **Recall@5 (Overall)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | **`≥ 0.80`** |
| **Recall@5 (`exact_number` / `exact_code`)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Highest |
| **Recall@5 (`synonym`)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Highest |
| **Recall@20 (Shortlist for Reranker)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | **`≥ 0.90`** |
| **MRR@10** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Highest |
| **Zero-Hit Rate (%)** | `0%` | *[TBD]* | *[TBD]* | `0%` | `0%` |
| **Avg Latency (ms)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Low |

### 5.2 Reranker & Gate (`K0` – `K2` on `R3` Top-20)
| Metric | `K0` None | `K1` `MiniLM-L-6` (CPU) | `K2a` `bge-reranker-v2-m3` (CPU) | `K2b` `bge-reranker-v2-m3` (GPU `fp16`) | Target |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hit@1** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Highest |
| **Recall@5** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | **`≥ 0.80`** |
| **MRR@10** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Highest |
| **OOS Refusal Rate (at best `τ`)** | N/A | *[TBD]* | *[TBD]* | *[TBD]* | **`≥ 0.50`** *(Gate 1 alone)* |
| **False Refusal Rate (at best `τ`)** | `0%` | *[TBD]* | *[TBD]* | *[TBD]* | **`≤ 0.10`** |
| **Avg Rerank Latency (ms)** | `0 ms` | *[TBD]* | *[TBD]* | *[TBD]* | **`< 1,000 ms`** (GPU) |
| **Peak RAM / VRAM (GB)** | `0 GB` | *[TBD]* | *[TBD]* | *[TBD]* | Fits tier |
