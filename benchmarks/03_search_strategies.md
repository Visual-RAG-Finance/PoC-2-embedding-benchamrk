# Benchmark 3: Search Strategies & Financial Tokenization

**Project:** Finance Visual Document RAG Assistant (Group 24)  
**Purpose:** Explain *what* Dense, Keyword (BM25/FTS), and Hybrid Search are, *why* financial numbers break standard search, and *what* our benchmark proves.

---

## 1. What Are the Search Strategies?
- **Dense Search (Semantic):** Matches query meaning to chunk meaning using `BGE-M3` vectors and cosine similarity. Great at **synonyms** (`"revenue"` ↔ `"net sales"`).
- **Keyword / Lexical Search (BM25 or PostgreSQL FTS):** Matches exact words/tokens using an inverted index weighted by term rarity (**IDF**). Great at **exact numbers & codes** (`(4,890)`, `10-K`).
- **Hybrid Search (RRF, `k = 60`):** Runs **both** Dense and Keyword search in parallel and merges their rank positions using **Reciprocal Rank Fusion**:
  $$\text{RRF}(d) = \frac{1}{60 + \text{rank}_{\text{dense}}(d)} + \frac{1}{60 + \text{rank}_{\text{keyword}}(d)}$$

---

## 2. Why We Benchmark This (Financial Edge Cases)
Financial reports break single-mode search in opposite ways:
1. **Dense-only fails on exact digits:** Embeddings treat `(4,890)` and `(5,411)` as generic numbers. In our PoC run, `BGE-M3` alone missed `(4,890)` completely (`exact_number` `MRR = 0.27`, `Co@1 = 0.40`).
2. **Standard keyword tokenizers corrupt financial symbols:**
   - `4,200` → splits into `['4', '200']` (destroying BM25 rarity/IDF).
   - `(1,240)` / `(4,890)` → strips parentheses, erasing the **accounting negative (loss) sign**.
   - `10-K` → splits into `['10', 'k']`.
   - `FY2024` → appears **0 times** literally across our 3,960 chunks (reports write `"fiscal 2024"` in 221 chunks).

---

## 3. What We Benchmark (Competitors & Technology)

| Competitor | Algorithm & Technology | What It Tests |
| :--- | :--- | :--- |
| **`dense`** | L2-normalized Cosine Similarity (`NumPy` / `pgvector`) | Pure semantic baseline |
| **`bm25_std`** | Okapi BM25 (`k1=1.5, b=0.75`) + standard regex `[a-z0-9]+` | Standard lexical baseline |
| **`bm25_fin`** | Okapi BM25 + financial tokenizer (`4200`, `neg_4890`, `10-k`, `non-gaap`, without `"fiscal"` dilution) | Exact financial number & loss-sign matching |
| **`hybrid_rrf` ★ *(Target)*** | RRF (`k = 60`) fusing Top-20 `dense` + Top-20 `bm25` | Consensus ranking combining both worlds |
| **`sql_fts`** *(Optional)* | SQLite `FTS5` native `bm25()` or PostgreSQL `tsvector ('english')` + `ts_debug()` | Real production SQL FTS comparison |

### Definition & How Each Competitor Works
- **`dense` (Vector / Semantic Search):** Embeds the user query with `BAAI/bge-m3`, L2-normalizes both the query vector and all chunk vectors, and computes cosine similarity (`doc_embs @ q_vec`). Finds chunks with similar *meaning* even when exact words differ (`"top-line revenue"` → `"net sales"`), but treats exact digits like `(4,890)` as generic numbers.
- **`bm25_std` (Standard Okapi BM25):** Tokenizes text with a basic alphanumeric regex (`[a-z0-9]+`) and builds an inverted index. Scores each chunk using term frequency with saturation ($k_1 = 1.5$), corpus-wide rarity (**IDF**), and chunk-length normalization ($b = 0.75$). Fast (`< 5 ms`), but splits `4,200` into `['4', '200']` and strips negative parentheses from `(4,890)`.
- **`bm25_fin` (Financial-Aware Okapi BM25):** Uses the same Okapi BM25 scoring formula, but replaces the tokenizer with financial regex rules that preserve comma-normalized numbers (`4,200` → `4200`), accounting negatives (`(4,890)` → `neg_4890`), and hyphenated codes (`10-K` → `10-k`, `non-GAAP` → `non-gaap`) so rare financial figures retain high IDF weight.
- **`hybrid_rrf` (Hybrid Search with Reciprocal Rank Fusion, `k = 60`):** Runs `dense` and `bm25` independently to get two Top-20 ranked lists, then merges them by rank position ($\frac{1}{60 + \text{rank}_{\text{dense}}} + \frac{1}{60 + \text{rank}_{\text{bm25}}}$). Ignores incompatible raw score scales and promotes chunks supported by both semantic and exact-match signals.
- **`sql_fts` (Database Full-Text Search):** Runs keyword search directly inside SQL—either **PostgreSQL FTS** (`to_tsvector('english', content)` + `websearch_to_tsquery` + `ts_rank_cd`, matching our production DB) or **SQLite `FTS5`** (`MATCH` + native `bm25()`). Tests real database tokenization behavior (`ts_debug`) rather than Python-only BM25.

---

## 4. Controlled Test Setup & Metrics
- **Held Fixed:** Chunker = `recursive_500t`, Embedder = `BAAI/bge-m3`, Reranker = `none`, frozen 5-bucket query set.
- **Metrics Evaluated:**
  - **Tokenization Audit:** Raw token output on `4,200`, `(1,240)`, `(4,890)`, `10-K`, `FY2024`, `non-GAAP`.
  - **Per-Category Accuracy:** `Recall@5`, `Recall@20`, `MRR@10`, `Co@1`, and **`Zero-Hit Rate`** across `exact_number`, `exact_code`, `synonym`, and `multi_company`.
  - **Latency:** Avg & P95 ms per query.

---

## 5. Expected Outcome & Decision
- **Dense** wins on `synonym` (`0.80` vs. `0.60`); **BM25 (financial)** hits **`1.00`** on `exact_number` in `< 5 ms`.
- **Hybrid RRF (`k = 60`)** combines both strengths—achieving **`Recall@20 ≥ 0.90`** and **`Co@1 = 0.95`** so the downstream reranker receives high-recall candidates across every query type.
