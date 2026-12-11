# Retrieval Benchmark & Memory Footprint Findings

**Project:** Finance Visual Document RAG Assistant (Group 24 Capstone)  
**Scope:** Standalone `BAAI/bge-m3` Dense vs. BM25 Keyword vs. Hybrid RRF vs. Hybrid + Reranked (`BAAI/bge-reranker-v2-m3`), plus Index-Time Embedding vs. Query-Time Reranking RAM/VRAM profiling  
**Date:** 7 December 2026  

> **Scope Note (Access Control):** All experiments in this PoC run over a flat, public multi-company annual report corpus. **SQL RBAC (document ownership, company-wide vs. restricted visibility, user/group grants, and personal collection scoping) is intentionally deferred to the backend build** (see [docs/diagrams/DATABASE.md](../docs/diagrams/DATABASE.md) and [docs/API_CONTRACT.md](../docs/API_CONTRACT.md)).

---

## 1. Executive Summary

We benchmarked our local retrieval pipeline on **3,960 chunks** extracted from **6 real 2024 Annual Reports** (NVIDIA, Alphabet, Amazon, Apple, Microsoft, Walmart) across **20 manually verified financial queries** covering exact numbers/accounting negatives, filing/period codes, financial synonyms, and multi-company disambiguation.

### Headline Results
1. **Two-stage Hybrid + Reranked clearly wins on accuracy:**
   - **Recall@5 (`Hit@5`)** jumped **+15 percentage points** from **`0.70` (14/20)** (Dense, BM25, or Hybrid RRF alone) to **`0.85` (17/20)** with `BAAI/bge-reranker-v2-m3`.
   - **MRR** improved from **`0.49`** (Dense alone) and **`0.63`** (Hybrid RRF) to **`0.70`**.
   - **Top-1 Company Accuracy (`Co@1`)** reached **`0.95` (19/20)**, eliminating almost all cross-company confusion.
   - **`exact_code`** reached **`1.00` (5/5)** and **`exact_number`** reached **`0.80` Recall@5 / `0.80` MRR** (all 4 candidates entering Top 20 were promoted to Rank #1).
2. **Dense and Lexical search have strictly complementary strengths:**
   - **BGE-M3 Dense** beat BM25 on **synonyms** (`Recall@5 = 0.80` vs. `0.60`), but failed on **exact numbers** (`Recall@5 = 0.60`, `MRR = 0.27`, `Co@1 = 0.40`).
   - **BM25 (Financial Tokenizer)** hit **`1.00` Recall@5 / `0.87` MRR** on **exact numbers** (`4,200`, `(4,890)`, `(10,566)`) in **2.6 ms/query**, proving that preserving commas, accounting negative parentheses, and hyphens matters—while naive `FY2024 → fiscal` expansion diluted `exact_code` scoring.
3. **Hardware Reality Check (CPU-only `i5-13420H` / 16 GB RAM):**
   - **RAM fits comfortably:** Peak RAM was **`2.32 GB`** for index-time embedding (`bge-m3`) and **`3.14 GB`** for query-time reranking (`bge-reranker-v2-m3`)—well within 16 GB RAM when run separately.
   - **CPU latency is the bottleneck:** Bulk embedding ran at **`0.60 chunks/sec`** (~110 min for 3,960 chunks), confirming that ingestion **must run asynchronously in the RQ worker** (and on GPU on the company server). Query-time CPU reranking of Top-20 un-truncated table chunks averaged **`48.4 s/query`** (P95 `104.8 s`), proving that **production reranking must run on GPU (`fp16`)**—and CPU dev laptops should cap `max_length=512` and/or rerank Top-10 instead of Top-20.

---

## 2. Corpus, Hardware & Evaluation Methodology

### 2.1 Multi-Company Financial Corpus
6 public 2024 Annual Reports parsed with `pdfplumber` ([src/ingestion.py](src/ingestion.py)) and chunked with [src/chunking.py](src/chunking.py) (`CHUNK_SIZE = 1000` chars, `CHUNK_OVERLAP = 150` chars, tables kept whole):

| Company | Document | Chunks |
| :--- | :--- | :---: |
| Walmart | `2024_Walmart_Annual_Report.pdf` | 1,005 |
| NVIDIA | `2024-Nvidia_Annual_Report.pdf` | 959 |
| Apple | `2024_Apple_Annual_Report.pdf` | 627 |
| Amazon | `2024_Amazon_Annual_Report.pdf` | 515 |
| Alphabet | `2024_Alphabet_Annual_Report.pdf` | 491 |
| Microsoft | `2024_Microsoft_Annual_Report.pdf` | 363 |
| **Total** | **6 Annual Reports** | **3,960** |

### 2.2 Test Set & Metrics ([data/test_queries.json](data/test_queries.json))
- **20 verified queries** (`N = 5` per bucket): `exact_number`, `exact_code`, `synonym`, `multi_company`.
- **Recall@5 (`Hit@5`) & Hit@20:** Page-level `(document, page)` match in Top 5 (LLM context budget) and Top 20 (reranker candidate pool). *(Each query has 1 ground-truth page, so `Hit@5` = `Recall@5`.)*
- **MRR:** Mean Reciprocal Rank (`1 / rank` of the first matching page).
- **Co@1:** % of queries where Rank #1 belongs to the expected company.
- **Zero%:** % of queries returning 0 results.
- **Latency:** Mean and P95 milliseconds per query.

### 2.3 Measured Hardware
- **CPU Test Machine (Tier C — CPU-only):** `13th Gen Intel(R) Core(TM) i5-13420H` · `16 GB RAM` · `Intel(R) UHD Graphics` (no NVIDIA CUDA GPU).
- **GPU Test Machine (Pending):** Teammate NVIDIA laptop (e.g., Laptop 1 RTX 3050 4 GB) or Colab T4 for the `--device cuda` rows in §5.

---

## 3. Financial Tokenization Edge-Case Audit

From `python src/benchmark.py --inspect-tokens`:

| Input | Standard Tokenizer (`[a-z0-9]+`) | Financial Tokenizer | Literal Matches in 3,960 Chunks |
| :--- | :--- | :--- | :---: |
| `4,200` | `['4', '200']` | `['4200', '4', '200']` | 6 chunks |
| `(1,240)` | `['1', '240']` | `['neg_1240', '1240', '1', '240']` | — |
| `(4,890)` | `['4', '890']` | `['neg_4890', '4890', '4', '890']` | 6 chunks |
| `(10,566)` | `['10', '566']` | `['neg_10566', '10566', '10', '566']` | 4 chunks |
| `10-K` | `['10', 'k']` | `['10-k', '10', 'k']` | 266 chunks |
| `FY2024` | `['fy2024']` | `['fy2024', 'fiscal', '2024']` | **0 chunks** (`fiscal 2024`: 221) |
| `FY 2024` | `['fy', '2024']` | `['fy', '2024']` | **0 chunks** |
| `non-GAAP` | `['non', 'gaap']` | `['non-gaap', 'non', 'gaap']` | 78 chunks |

**Takeaway:** Standard tokenization splits comma-formatted numbers into high-frequency digits (destroying BM25 IDF) and strips accounting negative parentheses `(4,890)`. Meanwhile, `FY2024` never appears literally in any of the 6 reports—showing why dense retrieval (`BGE-M3`) is essential alongside lexical search.

---

## 4. Retrieval Quality & Query Latency Results

Sources: [benchmark_all_standard.json](results/benchmark_all_standard.json), [benchmark_all_financial.json](results/benchmark_all_financial.json), [rerank_standard_cpu.json](results/rerank_standard_cpu.json).

### 4.1 Overall Comparison (`N = 20` Queries)

| Retrieval Pipeline | Recall@5 (`Hit@5`) | Hit@20 | MRR | Zero% | Co@1 | Avg Latency | P95 Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standalone BGE-M3 Dense (Ollama, CPU)** | 0.70 | 0.75 | 0.49 | 0.0% | 0.85 | 2,183 ms | 2,220 ms |
| **Standalone BM25 (Standard)** | 0.70 | **0.95** | 0.67 | 0.0% | 0.85 | 3.6 ms | 5.6 ms |
| **Standalone BM25 (Financial)** | 0.70 | 0.90 | 0.61 | 0.0% | 0.75 | **2.6 ms** | **3.8 ms** |
| **Hybrid RRF (BGE-M3 + BM25-Std, `k=60`)** | 0.70 | 0.90 | 0.63 | 0.0% | **0.95** | 2,303 ms | 2,343 ms |
| **Hybrid RRF (BGE-M3 + BM25-Fin, `k=60`)** | 0.70 | 0.90 | 0.58 | 0.0% | 0.90 | 2,186 ms | 2,222 ms |
| **Hybrid (Std) + Reranked (`bge-reranker-v2-m3`, CPU)** | **0.85** | 0.90 | **0.70** | 0.0% | **0.95** | 48,424 ms* | 104,788 ms* |

*\*Rerank-only latency on CPU (`i5-13420H`, `fp32`, `batch_size=8`, un-truncated table chunks up to 4,000+ chars). See §5 & §6 for GPU and optimization analysis.*

### 4.2 Per-Category Breakdown (`N = 5` per Bucket)

| Category | Metric | BGE-M3 Dense | BM25 (Std) | BM25 (Fin) | Hybrid RRF (Std) | Hybrid + Reranked |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`exact_number`** | Recall@5 / Hit@20 | 0.60 / 0.60 | 0.80 / 1.00 | **1.00 / 1.00** | 0.60 / 0.80 | **0.80** / 0.80 |
| | MRR / Co@1 | 0.27 / 0.40 | 0.82 / 1.00 | **0.87 / 1.00** | 0.52 / 1.00 | **0.80 / 1.00** |
| **`exact_code`** | Recall@5 / Hit@20 | 0.60 / 0.80 | 0.60 / 1.00 | 0.40 / 0.80 | 0.60 / 1.00 | **1.00 / 1.00** |
| | MRR / Co@1 | 0.52 / 1.00 | 0.55 / 0.60 | 0.36 / 0.40 | 0.50 / 0.80 | **0.62** / 0.80 |
| **`synonym`** | Recall@5 / Hit@20 | **0.80** / 0.80 | 0.60 / 0.80 | 0.60 / 0.80 | **0.80** / 0.80 | **0.80** / 0.80 |
| | MRR / Co@1 | 0.52 / 1.00 | 0.49 / 0.80 | 0.49 / 0.80 | **0.70 / 1.00** | **0.70 / 1.00** |
| **`multi_company`** | Recall@5 / Hit@20 | 0.80 / 0.80 | 0.80 / 1.00 | 0.80 / 1.00 | 0.80 / 1.00 | 0.80 / **1.00** |
| | MRR / Co@1 | 0.64 / 1.00 | **0.83 / 1.00** | 0.73 / 0.80 | 0.82 / 1.00 | 0.68 / **1.00** |

### 4.3 Remaining 3 Misses After Hybrid + Reranking
- **`q01` (`exact_number` — `(4,890)`):** Missed Stage-1 `standard` Hybrid Top-20 (`rank = None`). Note that `BM25 (financial)` (`neg_4890`) found `q01` inside Top 5 and lifted Hybrid `exact_number` `Hit@20` to `1.00`.
- **`q13` (`synonym` — `"product innovation and engineering"` → R&D):** Missed Stage-1 Top-20 in both engines (`rank = None`).
- **`q18` (`multi_company` — Alphabet consolidated revenues):** Reranker ranked **Alphabet p58** (official Consolidated Statements of Income) at #1 instead of p39 (MD&A summary)—both pages contain the same revenue figures, meaning effective accuracy is **18/20 (90%)**.

---

## 5. Peak RAM / VRAM Footprint (Index-Time vs. Query-Time, CPU vs. GPU)

Measured in **separate Python processes** via `psutil` background polling (50 ms interval) so index-time embedding and query-time reranking footprints stay isolated. Sources: [profile_embed_cpu.json](results/profile_embed_cpu.json), [rerank_standard_cpu.json](results/rerank_standard_cpu.json).

| Stage | Model | Device / Precision | Peak RAM | Peak VRAM | Speed / Latency | Notes |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **Index-time embedding** | `BAAI/bge-m3` | **CPU** (`fp32`, bs=8) | **2.32 GB** | 0.00 GB | **0.60 chunks/sec** (33.4 s / 20 chunks; ~110 min est. for 3,960 chunks) | `i5-13420H`, 16 GB RAM; 1024-dim output |
| **Query-time reranking** | `BAAI/bge-reranker-v2-m3` | **CPU** (`fp32`, bs=8) | **3.14 GB** | 0.00 GB | **48.4 s/query avg** (P95: **104.8 s**) for Top-20 pairs | `i5-13420H`, 16 GB RAM; slowed by un-truncated 4,000-char tables |
| **Index-time embedding** | `BAAI/bge-m3` | **GPU** (`fp16`, bs=8) | *Pending CUDA run* | *Pending (~1.3–1.8 GB est.)* | *Pending* | Run: `python src/benchmark_rerank_profile.py --task profile-embed --device cuda --sample-size 100` |
| **Query-time reranking** | `BAAI/bge-reranker-v2-m3` | **GPU** (`fp16`, bs=8) | *Pending CUDA run* | *Pending (~1.3–1.8 GB est.)* | *Pending* | Run: `python src/benchmark_rerank_profile.py --task rerank --device cuda --tokenizer standard` |

*(Note: First-run `model_load_s` values of ~544–572 s included one-time 2.27 GB HuggingFace downloads; warm disk load took ~2 s.)*

---

## 6. Architecture Recommendations for the Backend Build

1. **Keep the 2-Stage Hybrid + Reranked Architecture:** Hybrid RRF (`BGE-M3` + Keyword) + `bge-reranker-v2-m3` lifted `Recall@5` from `0.70` → `0.85` (effectively `0.90` counting dual-page income statements) and `Co@1` to `0.95`.
2. **Refine Financial Lexical Tokenization (Keep Numbers/Negatives, Skip `"fiscal"` Expansion):**
   - Preserve comma-normalized numbers (`4200`), accounting negatives (`neg_4890`), and hyphenated codes (`10-k`, `non-gaap`)—this raised `exact_number` `Recall@5` to `1.00`.
   - Do **not** expand `FY2024 → fiscal 2024` in lexical search (it diluted `q06` scores on date-headed tables); let `BGE-M3` handle `FY2024` semantically.
3. **Run Both Encoders on GPU on the Company Server; Optimize CPU Dev Laptops:**
   - **Company server (≥ 12–24 GB VRAM):** Run `bge-m3` (index-time in RQ worker) and `bge-reranker-v2-m3` (query-time) on GPU in `fp16` (~1.3–1.8 GB VRAM each).
   - **CPU-only dev laptops (Tier C):** Never leave `CrossEncoder` un-truncated on 4,000-char tables (`48.4 s/query`). Set `max_length=512` on `bge-reranker-v2-m3` and/or reduce rerank candidates to Top-10 during local CPU development (expected 4–8× speedup).
4. **Backend Next Steps (Deferred Out of PoC Scope):**
   - Implement **SQL RBAC** (`document_access`, `document_user_grants`, `document_group_grants`, and personal `collections`) inside both PostgreSQL `pgvector` and PostgreSQL FTS queries.
   - Replace `pdfplumber` with **Docling** (preventing duplicate text + table chunks and capping oversized table chunks).
   - Prepend `[Company / Document Name | Section | Page]` headers to chunk text before embedding/FTS indexing.
   - Complete the 2 `--device cuda` profiling commands on a teammate's NVIDIA GPU machine to fill in the GPU VRAM rows in §5.
