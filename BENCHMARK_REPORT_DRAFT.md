# Embedding & Retrieval Benchmark Report (Draft)

**Project:** Finance Visual Document RAG Assistant (Group 24 Capstone)  
**Experiment:** Standalone `BAAI/bge-m3` Dense Search vs. BM25/FTS Keyword Search & Hybrid RRF on a Multi-Company Financial Corpus  
**Status:** Draft — Living Document (update as BM25-financial, PostgreSQL FTS, and reranker experiments are added)  
**Date:** 7 December 2026  

---

## 1. Executive Summary

This report documents our empirical retrieval benchmark on a **6-company 2024 Annual Report corpus** (`3,960` chunks from NVIDIA, Alphabet, Amazon, Apple, Microsoft, and Walmart). Rather than relying on public general-domain leaderboards (MTEB), we evaluated our planned local retrieval stack directly on financial text—explicitly testing **exact financial tokenization edge cases** (`4,200`, `(1,240)`, `(4,890)`, `10-K`, `FY2024`, `non-GAAP`), **financial synonyms**, and **multi-company disambiguation**.

### Key Findings So Far
1. **Neither dense nor keyword search wins alone:**
   - **Standalone `BGE-M3` Dense** excelled on **financial synonyms** (`Hit@5 = 0.80`, `Co@1 = 1.00`) but struggled on **exact financial numbers & accounting negatives** (`Hit@5 = 0.60`, `MRR = 0.27`, `Co@1 = 0.40`), missing `(4,890)` completely.
   - **Standalone `BM25` (Standard Tokenizer)** dominated **exact numbers** (`Hit@5 = 0.80`, `Hit@20 = 1.00`, `MRR = 0.82`) in **3.0–3.6 ms/query**, but dropped on **synonyms** (`Hit@5 = 0.60`, `MRR = 0.49`) and **exact-code company precision** (`Co@1 = 0.60`).
2. **Financial Tokenization (`neg_4890`, `4200`, `10-k`) produced a major win—and a clear trade-off:**
   - **Win on `exact_number`:** Preserving comma numbers and accounting negatives lifted `BM25` `exact_number` to a **perfect `Hit@5 = 1.00` (5/5), `Hit@20 = 1.00`, `MRR = 0.87`**, pulling `q01` (`(4,890)`) from `rank = 12` (standard) and `rank = None` (BGE-M3) into the Top 5—and lifting **Hybrid RRF `exact_number` `Hit@20` from `0.80` → `1.00`**.
   - **Trade-off on `exact_code`:** Expanding `FY2024 → ['fy2024', 'fiscal', '2024']` diluted BM25 scoring on `q06` (`exact_code` `Hit@5` dropped `0.60 → 0.40`), because NVIDIA's p126 table uses `"Year Ended Jan 28, 2024"` rather than the word `"fiscal"`. Conclusion: **keep number/negative/hyphen preservation, but avoid blindly injecting `"fiscal"` in lexical expansion** (let `BGE-M3` handle `FY2024` semantically).
3. **Hybrid Fusion (RRF, `k=60`) delivers the best cross-company & semantic balance:**
   - Lifted **Top-1 Company Accuracy (`Co@1`)** from `0.85` (either engine alone) to **`0.95` (19/20)** (standard) / `0.90` (financial).
   - Lifted **Synonym MRR** from `0.52` (BGE-M3) and `0.49` (BM25) to **`0.70`**.
   - Maintained **Overall `Hit@20 = 0.90`** across both standard and financial hybrid runs (giving the downstream `bge-reranker-v2-m3` high-recall candidates).

---

## 2. Retrieval Workload & Embedding Model Selection Criteria

Before benchmarking, we defined our production RAG workload (per [TECH_STACK.md](../docs/TECH_STACK.md)):

- **Domain:** Corporate financial filings (annual reports, Form 10-K, income statements, balance sheets, cash flow tables).
- **Search Pattern:** **Asymmetric RAG** — short employee questions matching ~200–500 token narrative chunks or full Markdown financial tables (up to ~4,000+ characters).
- **Privacy Constraint:** **100% on-premise** — company documents and queries must never leave the local network, ruling out hosted commercial embedding APIs (`text-embedding-3-*`, Cohere, Voyage).
- **Language Roadmap:** English first (Prototype 1), adding **Khmer + cross-language retrieval** in Prototype 2 without re-embedding the database.

### Why `BAAI/bge-m3` Was Selected (Four-Key Evaluation)

| Criterion | Project Requirement | `BAAI/bge-m3` Fit |
| :--- | :--- | :--- |
| **Dimensionality** | Balance accuracy vs. PostgreSQL `pgvector` HNSW RAM/storage | **1,024 dims** (~16.2 MB for 3,960 chunks; ~205 MB raw for 50k chunks in `float32`) |
| **Context Length** | Must not silently truncate large financial tables (~1,000+ tokens) | **8,192 tokens** (avoids the 256/512-token truncation of MiniLM / BGE-small) |
| **Multilingual** | English now + Khmer & cross-lingual later without re-indexing | **100+ languages** (including Khmer) in a shared vector space |
| **Domain Specificity** | General-purpose model; must handle financial jargon & exact figures | Strong on financial synonyms; paired with **BM25/PostgreSQL FTS + Reranker** for exact numbers/codes |

---

## 3. Experimental Setup

### 3.1 Multi-Company Corpus
Extracted via `pdfplumber` ([src/ingestion.py](src/ingestion.py)) and chunked via [src/chunking.py](src/chunking.py) (`CHUNK_SIZE = 1000` chars, `CHUNK_OVERLAP = 150` chars, tables preserved whole):

| Company | Source Document | Chunks |
| :--- | :--- | :---: |
| Walmart | `2024_Walmart_Annual_Report.pdf` | 1,005 |
| NVIDIA | `2024-Nvidia_Annual_Report.pdf` | 959 |
| Apple | `2024_Apple_Annual_Report.pdf` | 627 |
| Amazon | `2024_Amazon_Annual_Report.pdf` | 515 |
| Alphabet | `2024_Alphabet_Annual_Report.pdf` | 491 |
| Microsoft | `2024_Microsoft_Annual_Report.pdf` | 363 |
| **Total** | **6 Annual Reports** | **3,960** |

### 3.2 Engines Evaluated
- **BGE-M3 Dense:** Embedded once via local Ollama (`bge-m3:latest`) into `data/embeddings.npy` (`3960 × 1024`, `float32`). Query and document vectors are **L2-normalized** before computing exact cosine similarity (`doc_embs @ q_vec`).
- **BM25 Keyword (Standard):** Okapi BM25 (`k1 = 1.5`, `b = 0.75`) with standard alphanumeric tokenization (`[a-z0-9]+`).
- **Hybrid RRF:** Reciprocal Rank Fusion (`k = 60`) merging Top-20 dense ranks and Top-20 BM25 ranks.
- *Pending updates:* BM25 (`--tokenizer financial`), PostgreSQL FTS (`to_tsvector('english', ...)`), and `bge-reranker-v2-m3`.

### 3.3 Evaluation Dataset & Metrics
20 manually verified ground-truth queries in [data/test_queries.json](data/test_queries.json), evenly split into 4 categories (`N = 5` each): `exact_number`, `exact_code`, `synonym`, and `multi_company`.

- **Hit@5 / Hit@20:** Page-level match (`(document, page)`) in Top 5 (LLM context budget) and Top 20 (reranker candidate budget).
- **MRR (Mean Reciprocal Rank):** Average `1 / rank` of the first matching page (`1.00` = always Rank #1).
- **Zero% (Zero-Hit Rate):** % of queries returning 0 chunks.
- **Co@1 (Top-1 Company Accuracy):** % of queries where Rank #1 belongs to the expected company.
- **Avg / P95 Latency (ms):** End-to-end query time per retrieval call.

---

## 4. Financial Tokenization Edge-Case Audit

Running `python src/benchmark.py --inspect-tokens` demonstrated how standard lexical tokenization distorts financial symbols compared to a financial-aware tokenizer:

| Input | Standard Tokenizer | Financial Tokenizer | Corpus Matches (3,960 chunks) |
| :--- | :--- | :--- | :---: |
| `4,200` | `['4', '200']` | `['4200', '4', '200']` | 6 chunks |
| `(1,240)` | `['1', '240']` | `['neg_1240', '1240', '1', '240']` | — |
| `(4,890)` | `['4', '890']` | `['neg_4890', '4890', '4', '890']` | 6 chunks |
| `(10,566)` | `['10', '566']` | `['neg_10566', '10566', '10', '566']` | 4 chunks |
| `10-K` | `['10', 'k']` | `['10-k', '10', 'k']` | 266 chunks |
| `FY2024` | `['fy2024']` | `['fy2024', 'fiscal', '2024']` | **0 chunks** (`fiscal 2024`: 221) |
| `FY 2024` | `['fy', '2024']` | `['fy', '2024']` | **0 chunks** |
| `non-GAAP` | `['non', 'gaap']` | `['non-gaap', 'non', 'gaap']` | 78 chunks |

**Key Takeaway:** Standard tokenization breaks comma-separated numbers into high-frequency digits (destroying BM25 IDF) and strips parentheses from accounting losses like `(4,890)`. Meanwhile, `FY2024` never appears literally in the corpus, showing why lexical search needs either normalization (`FY2024 → fiscal 2024`) or semantic fallback via `BGE-M3`.

---

## 5. Quantitative Benchmark Results

Sources: [results/benchmark_all_standard.json](results/benchmark_all_standard.json) and [results/benchmark_all_financial.json](results/benchmark_all_financial.json) (`N = 20` queries, `TOP_K = 20`).

### 5.1 Overall Comparison

| Retrieval Engine | Hit@5 | Hit@20 | MRR | Zero% | Co@1 | Avg ms | P95 ms |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standalone BGE-M3 Dense (Ollama)** | 0.70 | 0.75 | 0.49 | 0.0% | 0.85 | 2,183.1 | 2,220.3 |
| **Standalone BM25 (Standard)** | 0.70 | **0.95** | **0.67** | 0.0% | 0.85 | 3.6 | 5.6 |
| **Standalone BM25 (Financial)** | 0.70 | 0.90 | 0.61 | 0.0% | 0.75 | **2.6** | **3.8** |
| **Hybrid RRF (BGE-M3 + BM25-Standard, `k=60`)** | 0.70 | 0.90 | 0.63 | 0.0% | **0.95** | 2,303.4 | 2,343.2 |
| **Hybrid RRF (BGE-M3 + BM25-Financial, `k=60`)** | 0.70 | 0.90 | 0.58 | 0.0% | 0.90 | 2,185.7 | 2,222.4 |
| *Standalone PostgreSQL FTS (`english`)* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

### 5.2 Per-Category Breakdown

| Category (`N=5` each) | Metric | BGE-M3 Dense | BM25 (Std) | BM25 (Fin) | Hybrid (Std) | Hybrid (Fin) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`exact_number`** | Hit@5 / Hit@20 | 0.60 / 0.60 | 0.80 / 1.00 | **1.00 / 1.00** | 0.60 / 0.80 | 0.60 / **1.00** |
| | MRR / Co@1 | 0.27 / 0.40 | 0.82 / 1.00 | **0.87 / 1.00** | 0.52 / 1.00 | 0.55 / **1.00** |
| **`exact_code`** | Hit@5 / Hit@20 | 0.60 / 0.80 | 0.60 / **1.00** | 0.40 / 0.80 | 0.60 / **1.00** | 0.60 / 0.80 |
| | MRR / Co@1 | 0.52 / **1.00** | **0.55** / 0.60 | 0.36 / 0.40 | 0.50 / 0.80 | 0.38 / 0.60 |
| **`synonym`** | Hit@5 / Hit@20 | **0.80** / 0.80 | 0.60 / 0.80 | 0.60 / 0.80 | **0.80** / 0.80 | **0.80** / 0.80 |
| | MRR / Co@1 | 0.52 / **1.00** | 0.49 / 0.80 | 0.49 / 0.80 | **0.70 / 1.00** | **0.70 / 1.00** |
| **`multi_company`** | Hit@5 / Hit@20 | 0.80 / 0.80 | 0.80 / **1.00** | 0.80 / **1.00** | 0.80 / **1.00** | 0.80 / **1.00** |
| | MRR / Co@1 | 0.64 / **1.00** | **0.83 / 1.00** | 0.73 / 0.80 | 0.82 / **1.00** | 0.71 / **1.00** |

---

## 6. Qualitative Error Analysis & Observations

1. **Dense Failure vs. Financial Tokenizer Win on Exact Numbers (`q01`, `q04`):**
   - For `q01` (*"What segment had an operating loss of (4,890) million?"*): `BGE-M3` missed NVIDIA p126 completely (`rank = None`, returning Alphabet p44 at #1); `BM25 (standard)` ranked it **#12**; **`BM25 (financial)` (`neg_4890`) pulled it directly into Top 5** (`exact_number` `Hit@5 = 1.00`, `MRR = 0.87`), and **Hybrid (financial)** lifted `q01` from `rank = None` (standard hybrid) to **`rank = 7`** (`exact_number` `Hit@20 = 1.00`).
2. **Score-Dilution Trade-Off from Naive `FY2024` Expansion (`q06`):**
   - In `BM25 (financial)`, expanding `FY2024 → ['fy2024', 'fiscal', '2024']` hurt `q06` (`NVIDIA FY2024 total revenue`, dropping from Top 5 to `rank = None` and pulling NVIDIA p123 instead of p126), because p126 uses `"Year Ended Jan 28, 2024"` while narrative intro pages repeat `"fiscal"` heavily.
   - **Design takeaway:** Keep exact number/negative/hyphen tokens (`4200`, `neg_4890`, `10-k`) in lexical search, and let `BGE-M3` handle `FY2024` semantically instead of injecting `"fiscal"` into BM25.
2. **Lexical Failure on Synonyms (`synonym` bucket):**
   - `BGE-M3` achieved `Hit@5 = 0.80` vs. `BM25`'s `0.60`. Combining them with RRF lifted **Synonym MRR to `0.70`** (beating both standalone engines!).
3. **Why `TOP_K = 20` + Cross-Encoder Reranker Matters (`q07`):**
   - On `q07` (*Form 10-K access*), `BGE-M3` ranked NVIDIA p17 at **Rank #11** (`Hit@5 = 0`, `Hit@20 = 1`). Hybrid RRF maintains `Hit@20 = 0.90–1.00` across buckets, giving `bge-reranker-v2-m3` the right candidates to promote into Top 5.
4. **Duplicate Valid Pages in Annual Reports (`q06`, `q18`):**
   - On `q06` (`NVIDIA FY2024 total revenue`), `BGE-M3` returned NVIDIA p137 (Consolidated Statements of Income) instead of p126 (MD&A summary). On `q18` (`Alphabet consolidated revenues`), it returned Alphabet p58 instead of p39. Future updates to `test_queries.json` should include *all* valid pages reporting the same figure.
5. **Latency Profile:**
   - BM25 averaged **4.1 ms/query**, while Ollama `bge-m3:latest` averaged **2,139.6 ms/query** (CPU inference / HTTP overhead). In the production backend, we should benchmark `SentenceTransformer("BAAI/bge-m3")` loaded once in memory (CPU vs. GPU) to target `< 200 ms` query embedding latency.

---

## 7. Known PoC Limitations & Planned Next Updates

- [x] **Run `--tokenizer financial`:** Completed (`results/benchmark_all_financial.json`) and recorded in §5.
- [ ] **Refine Financial Tokenizer:** Keep `4200` / `neg_4890` / `10-k` preservation, remove `"fiscal"` expansion from `FY2024`, and re-test `exact_code`.
- [ ] **Test PostgreSQL FTS directly:** Run `ts_debug('english', ...)` and `websearch_to_tsquery` against the same 3,960 chunks in PostgreSQL 17 to match production [TECH_STACK.md](../docs/TECH_STACK.md).
- [ ] **Chunk Context Enrichment (A/B test):** Prepend `[Company: <name> | Document: <file> | Page: <p>]` to `chunk["content"]` and re-measure `Co@1` and `Hit@5`.
- [ ] **Remove duplicate text/table extraction:** Update ingestion so table text isn't duplicated inside both `text` and `table` chunks (production uses Docling).
- [ ] **Expand `test_queries.json`:** Grow from 20 to 40–50 queries, adding multi-page ground truth (e.g., MD&A + Consolidated Income Statement) and unanswerable queries to tune `MIN_RELEVANCE_SCORE`.
- [ ] **Add Stage-2 Reranker (`bge-reranker-v2-m3`):** Measure `Hit@5` and `MRR` lift on Top-20 Hybrid RRF candidates.
- [ ] **Compare Additional Local Embedding Models (Optional):** Benchmark `BAAI/bge-m3` against `all-MiniLM-L6-v2` (384-dim, 256-token) and `BAAI/bge-small-en-v1.5` (384-dim, 512-token) to empirically quantify the gap in context length and retrieval accuracy.
