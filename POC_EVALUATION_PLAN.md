# PoC RAG Evaluation Plan — Metrics, Competitors & Controlled Experiments

**Project:** Finance Visual Document RAG Assistant (Group 24 Capstone)  
**Corpus:** 6 Public 2024 Annual Reports (NVIDIA, Alphabet, Amazon, Apple, Microsoft, Walmart)  
**Scope Note:** All PoC experiments run on a flat public corpus; **SQL RBAC (ownership, visibility, user/group grants, and collection scoping) is deferred to the backend build.**

---

## 1. Frozen Evaluation Dataset Specification

To guarantee fair comparisons across all 5 benchmarks, every experiment runs on the **exact same frozen query set** (`data/test_queries.json` — 20 verified queries now, expanding to **50 frozen queries** for the final advisor run):

| Bucket | Target Count | What It Tests | Ground-Truth Fields |
| :--- | :---: | :--- | :--- |
| **1. Simple Lookups** | 10 | Single financial figure lookups across all 6 companies | `expected_document`, `expected_pages` (all valid pages), `expected_answer` |
| **2. Exact Financial Tokens** | 10 | Comma numbers (`4,200`, `60,922`), accounting negatives (`(4,890)`, `(10,566)`), filing/period codes (`10-K`, `non-GAAP`, `FY2024`) | `expected_document`, `expected_pages`, `expected_answer` |
| **3. Financial Synonyms** | 10 | Semantic intent where exact words are absent (`revenue` → `net sales`, `CapEx` → `Payments for property and equipment`, `profit` → `Net income`) | `expected_document`, `expected_pages`, `expected_answer` |
| **4. Period & Multi-Company Traps** | 10 | Disambiguating `2024` vs. `2023` figures on the same table and separating identical metrics across 6 companies | `expected_company`, `expected_document`, `expected_pages`, `expected_answer` |
| **5. Unanswerable (`NOT_COVERED`)** | 10 | Out-of-corpus companies (e.g., Tesla) & out-of-scope forecasts — tests `MIN_RELEVANCE_SCORE` gating and refusal | `expected_pages: []`, `expected_answer: "NOT_COVERED"` |

---

## 2. Shared Metric Definitions (Used Across Benchmarks)

| Metric | Formula / Meaning | Why It Matters |
| :--- | :--- | :--- |
| **Recall@1 / @5 / @20** *(Hit@K for 1-page ground truth)* | % of answerable queries where an expected `(document, page)` appears in Top `K` | `@5` = what the LLM reads; `@20` = what the reranker can rescue |
| **MRR@10** | Mean of `1 / rank` of the first correct page (`0` if outside Top 10) | Rewards putting the right page at **#1** instead of #5 |
| **Co@1 (Top-1 Company Acc)** | % of queries where Rank #1 belongs to `expected_company` | Measures cross-company bleed across the 6 annual reports |
| **Zero-Hit Rate (`Zero%`)** | % of queries returning 0 chunks | Exposes strict lexical / tokenizer mismatches (`FY2024`) |
| **Score Separation (`NOT_COVERED`)** | Gap between min Top-1 reranker score on Answerable Qs vs. max Top-1 score on Unanswerable Qs | Scientifically sets `MIN_RELEVANCE_SCORE` |
| **Latency (`Avg` / `P95` ms)** | End-to-end query time per stage | Checks interactive UX budget |
| **Peak RAM / VRAM (GB)** | Polled via `psutil` RSS + `torch.cuda.max_memory_allocated()` in isolated processes | Validates deployment on 16 GB laptops vs. GPU server |

---

## 3. The 5 Controlled PoC Benchmarks

> **Scientific Control Rule:** Change **only one dimension at a time** while holding the other 4 fixed.

---

### Benchmark 1: Chunking Strategies

- **Independent Variable (What Changes):** Chunking strategy
- **Controlled Variables (Fixed):** Embedder = `BAAI/bge-m3`, Store = `numpy`, Retriever = `hybrid_rrf`, Reranker = `none`

| Competitor | Technology / Method | Key Settings |
| :--- | :--- | :--- |
| **`fixed_v1`** *(Baseline)* | Sliding character split (`src/chunking.py`) | `1,000` chars, `150` overlap, no company header, raw whole tables |
| **`recursive_500t` ★** | Priority recursive split (`\n\n` → `\n` → `. ` → ` `) + `[Company \| Doc \| Page \| Type]` header + junk-table filter (`< 60` chars) + row-split oversized tables (`> 2,400` chars) repeating Markdown headers | `~500` tokens (`~2,000` chars), `15%` overlap (`300` chars) |
| **`page_level`** | 1 full page = 1 chunk (concatenated page text + tables) | No sub-page splitting |

- **Evaluated On:**
  1. **Corpus stats:** Total chunk count, avg/max chunk chars, % of chunks exceeding 512 tokens.
  2. **Retrieval quality:** `Recall@5`, `Recall@20`, `MRR@10`, **`Co@1`** (measures header impact on cross-company bleed!).
  3. **Downstream efficiency:** Index-time embedding speed & reranker latency (verifies whether splitting 4,000-char tables fixes CPU rerank slowdowns).
- **Decision Criterion:** Winner maximizes `Recall@5` and `Co@1` while keeping max table chunk size bounded for fast reranking and `LLM_NUM_CTX = 4096`.

---

### Benchmark 2: Embedding Models (100% Local / On-Premise)

- **Independent Variable (What Changes):** Embedding model
- **Controlled Variables (Fixed):** Chunker = winner of Benchmark 1 (`recursive_500t`), Store = `numpy`, Retriever = `dense` (standalone cosine similarity), Reranker = `none`

| Competitor | Backbone / Library | Dims | Max Tokens | Multilingual (Khmer)? | License |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`BAAI/bge-m3` ★** | XLM-RoBERTa (568M) · Ollama / `sentence-transformers` | 1,024 | **8,192** | **Yes (100+)** | MIT |
| **`BAAI/bge-small-en-v1.5`** | BERT-small (33M) · `sentence-transformers` | 384 | 512 | No (English) | MIT |
| **`all-MiniLM-L6-v2`** | MiniLM-L6 (22M) · `sentence-transformers` | 384 | **256** | No (English) | Apache-2.0 |
| **`intfloat/multilingual-e5-base`** *(Optional)* | XLM-RoBERTa-base (278M) · `sentence-transformers` (`query:`/`passage:` prefixes) | 768 | 512 | **Yes (100+)** | MIT |

- **Evaluated On:**
  1. **Retrieval accuracy:** Overall & per-bucket `Recall@1`, `Recall@5`, `Recall@20`, `MRR@10`, `Co@1` (especially **Synonyms** and **Long Table** queries where 256/512-token models truncate!).
  2. **Index-time cost (isolated process):** Peak RAM (GB), Peak VRAM (GB on GPU), throughput (`chunks/sec`), vector storage size (`N × dim × 4 bytes`).
  3. **Query-time latency:** Avg & P95 query embedding latency (ms).
  4. **Phase 2 readiness:** Cross-lingual Khmer capability without re-indexing.
- **Decision Criterion:** Highest `Recall@20` / `Recall@5` on financial tables & synonyms while satisfying on-premise + Phase 2 Khmer constraints.

---

### Benchmark 3: Search Strategies & Financial Tokenization

- **Independent Variable (What Changes):** Retrieval algorithm & lexical tokenizer
- **Controlled Variables (Fixed):** Chunker = `recursive_500t`, Embedder = `BAAI/bge-m3`, Store = `numpy` (or `sqlite` / `pgvector` for SQL FTS), Reranker = `none`

| Competitor | Algorithm / Technology | What It Tests |
| :--- | :--- | :--- |
| **`dense`** | L2-normalized Cosine Similarity (`doc_embs @ q_vec`) | Pure semantic baseline |
| **`bm25_std`** | Okapi BM25 (`k1=1.5, b=0.75`) + `[a-z0-9]+` tokenizer | Standard lexical baseline (splits `4,200`, strips `(4,890)`) |
| **`bm25_fin`** | Okapi BM25 + refined financial tokenizer (`4200`, `neg_4890`, `10-k`, `non-gaap` — no `"fiscal"` dilution) | Exact financial number & accounting negative precision |
| **`hybrid_rrf` ★** | Reciprocal Rank Fusion (`k = 60`) merging Top-20 `dense` + Top-20 `bm25` | Proves hybrid beats both standalone engines |
| **`sql_fts`** *(Optional)* | SQLite `FTS5` native `bm25()` or PostgreSQL `tsvector ('english')` + `ts_debug()` | Real SQL FTS behavior vs. Python BM25 |

- **Evaluated On:**
  1. **Tokenization Audit Table:** Exact token output on `4,200`, `(1,240)`, `(4,890)`, `10-K`, `FY2024`, `non-GAAP`.
  2. **Per-bucket accuracy:** `Recall@5`, `Recall@20`, `MRR@10`, `Co@1`, **`Zero-Hit Rate`**, proving Dense wins on `synonym`, BM25 wins on `exact_number`, and Hybrid wins overall.
  3. **Query latency:** Avg & P95 ms.
- **Decision Criterion:** Highest **Overall `Recall@20`** and **`Co@1`** across all 4 answerable buckets to feed the reranker.

---

### Benchmark 4: Rerankers & `NOT_COVERED` Threshold Calibration

- **Independent Variable (What Changes):** Stage-2 Cross-Encoder reranker & `max_length`
- **Controlled Variables (Fixed):** Chunker = `recursive_500t`, Embedder = `BAAI/bge-m3`, Stage-1 Retriever = `hybrid_rrf` (Top 20 candidates)

| Competitor | Model / Library | Params | Multilingual? | Key Setting |
| :--- | :--- | :---: | :---: | :--- |
| **`none`** *(Baseline)* | Pass-through Stage-1 RRF order | — | — | Top 5 directly |
| **`BAAI/bge-reranker-v2-m3` ★** | `CrossEncoder` (`sentence-transformers` / `PyTorch`) | 568M | **Yes** | Test `max_length=512` (CPU) and `fp16` (GPU) |
| **`cross-encoder/ms-marco-MiniLM-L-6-v2`** | `CrossEncoder` (`sentence-transformers` / `PyTorch`) | 22M | No (English) | Fast CPU baseline (~100 ms/query) |

- **Evaluated On:**
  1. **Promotion Lift:** Delta in **`Recall@1`**, **`Recall@5`**, and **`MRR@10`** before vs. after reranking.
  2. **`NOT_COVERED` Calibration:** Top-1 reranker score distribution on **Answerable** vs. **Unanswerable (`NOT_COVERED`)** queries → True Positive / False Refusal rate at candidate `MIN_RELEVANCE_SCORE` thresholds (`0.1`, `0.2`, `0.3`, `0.5`).
  3. **Query-time hardware cost (isolated process):** Peak RAM (GB), Peak VRAM (GB on GPU), Avg & P95 rerank latency (ms) on CPU vs. GPU.
- **Decision Criterion:** Best `Recall@5` + clean `NOT_COVERED` score separation within acceptable server GPU latency (`< 1–2 s`) and documented CPU dev-laptop settings (`max_length=512`).

---

### Benchmark 5: Vector & Keyword Stores (Storage & Search Backend)

- **Independent Variable (What Changes):** Storage / indexing engine
- **Controlled Variables (Fixed):** Chunker = `recursive_500t`, Embedder = `BAAI/bge-m3` (1024d), Retriever = `dense` & `hybrid_rrf`

| Competitor | Technology / Index | Docker Required? | Keyword Engine |
| :--- | :--- | :---: | :--- |
| **`numpy`** *(Exact Baseline)* | `float32` `.npy` brute-force cosine + JSON | No | Python BM25 |
| **`sqlite`** *(Zero-Docker SQL)* | `sqlite3` + `sqlite-vec` + `FTS5` (1 `.db` file) | No | Native SQLite `FTS5` `bm25()` |
| **`pgvector` ★** *(Production)* | PostgreSQL 17 + `pgvector` **HNSW** (`vector_cosine_ops`) + GIN `tsvector` | Yes (`docker compose up -d postgres`) | PostgreSQL `tsvector` (`english`) |

- **Evaluated On:**
  1. **Recall Parity (`HNSW` vs. Exact):** Does `pgvector` HNSW achieve the same `Recall@5` and `Recall@20` as exact NumPy cosine (`≥ 99%` parity)?
  2. **Index Build Time & Disk Footprint:** Time to insert & index chunks + disk size (MB).
  3. **Query Latency (`Avg` / `P95` ms):** Vector + keyword query time inside SQL vs. in-memory.
- **Decision Criterion:** Confirms `pgvector` HNSW + Postgres FTS preserves retrieval accuracy while supporting single-database SQL RBAC in the backend.

---

## 4. Optional Stage 6: End-to-End Generation & "Oracle Context" Audit (`qwen3:8b`)

Run on a focused **15-query subset** (5 exact figures, 5 synonyms/calculations, 5 `NOT_COVERED`) using local Ollama **`qwen3:8b`** (`temperature = 0.0`, `"think": false`, `num_ctx = 4096`):

- **Two conditions:**
  1. **Hybrid + Reranked Top-5** (real pipeline)
  2. **Oracle Top-5** (gold chunk guaranteed in prompt + 4 retrieved chunks)
- **Evaluated On:**
  - **Numerical & Unit Accuracy** (exact value, unit, reporting period)
  - **Citation Validity** (% of citations pointing to real retrieved chunk IDs)
  - **`NOT_COVERED` Abstention Accuracy** (0% hallucinations on unanswerable queries)
  - **Error Attribution Split:** `% Retrieval/Reranker Errors` vs. `% Generation/Prompt Errors`

---

## 5. Master Summary Table Template (For Final Advisor Report)

| Exp ID | Chunker | Embedder | Store | Retriever | Reranker | Recall@1 | Recall@5 | Recall@20 | MRR@10 | Co@1 | Avg ms | Peak RAM / VRAM |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| E01 | `fixed_v1` | `bge-m3` | `numpy` | `dense` | `none` | | 0.70 | 0.75 | 0.49 | 0.85 | 2,183 | — |
| E02 | `fixed_v1` | `bge-m3` | `numpy` | `bm25_std` | `none` | | 0.70 | 0.95 | 0.67 | 0.85 | 3.6 | — |
| E03 | `fixed_v1` | `bge-m3` | `numpy` | `hybrid_rrf` | `bge-reranker` | | 0.85 | 0.90 | 0.70 | 0.95 | 48,424* | 3.14 GB / 0 |
| E04+ | *`recursive_500t`...* | *...* | *...* | *...* | *...* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
