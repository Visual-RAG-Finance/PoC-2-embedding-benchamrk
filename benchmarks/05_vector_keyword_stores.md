# Benchmark 5: Vector & Keyword Stores (`NumPy` vs. `SQLite` vs. `pgvector`)

**Project:** Finance Visual Document RAG Assistant (Group 24)  
**Purpose:** Explain *what* a vector/keyword store does, *what* storage backends we benchmark, and *why* we verify `pgvector` HNSW + SQL FTS against local file-based baselines.

---

## 1. What Is a Vector & Keyword Store?
Once chunks are created and embedded into 1,024-dimensional vectors, they need to be **stored and indexed** so queries can search both vectors (semantic similarity) and text (keyword search) quickly alongside metadata (`company`, `document`, `page`).

- **Exact Search (Flat / NumPy):** Compares the query vector against *every* chunk vector. 100% exact, great for small PoCs.
- **Approximate Nearest Neighbor (HNSW in `pgvector`):** Builds a multi-layer graph index so search stays fast even as the database grows to hundreds of thousands of chunks.

---

## 2. Why We Benchmark Storage Backends
1. **Verify HNSW Recall Parity:** Because `pgvector` HNSW is *approximate*, we must confirm it achieves **≥ 99% of exact NumPy `Recall@5` / `Recall@20`** on our financial corpus.
2. **Test Real SQL Full-Text Search:** Our production stack ([TECH_STACK.md](../../docs/TECH_STACK.md)) uses **PostgreSQL 17 + `pgvector` + PostgreSQL FTS (`english`)** so vectors, keyword indexes, users, **SQL RBAC grants**, and cascading deletes live in **one database**.
3. **Evaluate Zero-Docker PoC Options:** On 16 GB CPU-only dev laptops, running a single-file **SQLite** database (`sqlite-vec` + built-in `FTS5 BM25`) or **NumPy** avoids Docker RAM overhead during rapid experimentation.

---

## 3. What We Benchmark (Competitors & Technology)

| Competitor | Underlying Technology | Keyword Engine | Docker Needed? | Role |
| :--- | :--- | :--- | :---: | :--- |
| **`numpy`** *(Exact Baseline)* | `float32` `.npy` matrix + JSON metadata (`numpy`) | Python Okapi BM25 | No | Exact brute-force cosine ground truth |
| **`sqlite`** *(Zero-Docker SQL)* | Python `sqlite3` + `sqlite-vec` + `FTS5` (1 `.db` file) | Native SQLite `FTS5` `bm25()` | No | Lightweight single-file SQL alternative for laptops |
| **`pgvector` ★ *(Production Target)*** | PostgreSQL 17 + `pgvector` **HNSW** (`vector_cosine_ops`) + **GIN `tsvector`** (`psycopg`, `pgvector`) | PostgreSQL `tsvector` (`english`) + `websearch_to_tsquery` | Yes (`docker compose up -d postgres`) | Real production backend validation |

### Definition & How Each Competitor Works
- **`numpy` (In-Memory Flat Matrix Store):** Saves all chunk embeddings as a contiguous `float32` array (`embeddings.npy`) and metadata in `chunks.json`. At query time, it computes an exact brute-force matrix dot product (`doc_embs @ q_vec`) over all chunks in `< 2 ms`, paired with an in-memory Python BM25 index. Zero setup and 100% exact recall, ideal as the ground-truth baseline.
- **`sqlite` (Single-File Embedded SQL Store — `sqlite-vec` + `FTS5`):** Stores chunks, metadata, vectors (`sqlite-vec` virtual table), and a native inverted index (`FTS5` virtual table with built-in SQL `bm25()`) inside **one local `.db` file**. Runs SQL vector + keyword queries directly from Python with **zero Docker or background server overhead**.
- **`pgvector` (Production PostgreSQL 17 + HNSW + GIN FTS):** Stores chunks, `vector(1024)` embeddings, and generated `tsvector` columns in PostgreSQL 17. Uses an **HNSW (Hierarchical Navigable Small World)** multi-layer graph index for fast approximate cosine search (`ORDER BY embedding <=> query_vec`) and a **GIN index** for `websearch_to_tsquery` keyword search—all in the same transactional database that will enforce **SQL RBAC** and cascading deletes in production.

*(Note: SQL RBAC audience filtering and personal collection scoping are deferred to the backend build; all PoC stores run on the same public 6-company corpus.)*

---

## 4. Controlled Test Setup & Metrics
- **Held Fixed:** Chunker = `recursive_500t`, Embedder = `BAAI/bge-m3` (1,024-dim), same 20–50 frozen queries.
- **Metrics Evaluated:**
  - **Recall Parity:** `pgvector` HNSW `Recall@5` & `Recall@20` vs. exact `numpy` cosine.
  - **SQL FTS vs. Python BM25:** `Recall@5`, `Zero-Hit Rate`, and PostgreSQL `ts_debug('english', ...)` output on `4,200`, `(1,240)`, `10-K`, `FY2024`.
  - **Operational Cost:** Index build time (s), disk footprint (MB), and Avg / P95 query latency (ms).

---

## 5. Expected Outcome & Decision
- **`numpy`** and **`sqlite`** provide ultra-fast, zero-Docker PoC iteration (`< 5 ms` search).
- **`pgvector` HNSW** is expected to match exact NumPy `Recall@5` / `Recall@20` within `< 1%` while unifying vectors, FTS, metadata, and **SQL RBAC** inside PostgreSQL 17 for the production backend.
