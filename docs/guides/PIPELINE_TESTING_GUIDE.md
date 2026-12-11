# Modular RAG Pipeline — Testing Guideline

This guide walks you step-by-step through testing all **5 controlled benchmarks** (plus optional Stage-6 `qwen3:8b` generation) using `run_experiment.py` and the modular `pipeline/` package.

---

## 1. Prerequisites & Optional Installs

Activate your `.venv` inside `poc-embedding-models/`:

```powershell
cd E:\Gen11-Y3-Capstone\VisualDocumentRAGAssistant\poc-embedding-models
.\.venv\Scripts\Activate.ps1
```

- **Already installed** (enough for `numpy` store, all chunkers, all embedders, BM25, Hybrid RRF, and Rerankers): `numpy`, `requests`, `sentence-transformers`, `torch`, `psutil`.
- **Required for your default `--store sqlite` (zero-Docker SQLite + `sqlite-vec` + `FTS5`):**
  ```powershell
  pip install sqlite-vec
  ```
- **Optional — to also compare `--store pgvector` (PostgreSQL 17 HNSW + Postgres FTS) in Benchmark 5:**
  ```powershell
  pip install "psycopg[binary]" pgvector
  # Start Postgres from the repo root:
  docker compose up -d postgres
  ```
- Make sure **Ollama** is running (`ollama list` should show `bge-m3:latest` and `qwen3:8b`).

---

## 2. Quick Smoke Test (Runs in ~10 Seconds Using Cached `fixed_v1` + `bge-m3` into `sqlite-vec`)

Verify everything works end-to-end before running the full checklist:

```powershell
python run_experiment.py --chunker fixed_v1 --embedder ollama_bge_m3 --store sqlite --retriever hybrid_rrf --reranker none
```

Check that it creates `data/cache/sqlite_fixed_v1__ollama_bge_m3.db`, prints the metrics table (`R@1`, `R@5`, `R@20`, `MRR@10`, `Co@1`, `Avg ms`), and appends a row to `results/experiments_summary.md`.

---

## 3. Complete One-by-One Master Test Case Checklist (T01 – T22, Default `--store sqlite`)

Run these **one command at a time** so Peak RAM stays isolated per run. Every run automatically appends its row to `results/experiments_summary.md`, saves detailed JSON to `results/exp_*.json`, and stores vectors + `FTS5` index in `data/cache/sqlite_<chunker>__<embedder>.db`.

> **Tip on Caching:** The first time a `(chunker, embedder)` pair runs, it saves chunks to `data/cache/chunks_<chunker>.json` and vectors to `data/cache/emb_<chunker>__<embedder>.npy`. Every subsequent run reuses those cached vectors in `< 0.1 s` (zero re-embedding!).

### Benchmark 1: Chunking Strategies (`T01` – `T04`)
*Fixed: `ollama_bge_m3` (or `st_bge_small` for fast CPU runs) + `sqlite` + `hybrid_rrf` + `none`*

- [x] **T01 (`fixed_v1` baseline):**
  ```powershell
  python run_experiment.py --chunker fixed_v1 --embedder ollama_bge_m3 --store sqlite --retriever hybrid_rrf --reranker none
  ```
- [x] **T02 (`recursive_500t` target — caches embeddings for T05–T22!):**
  ```powershell
  python run_experiment.py --chunker recursive_500t --embedder ollama_bge_m3 --store sqlite --retriever hybrid_rrf --reranker none
  ```
- [ ] **T03 (`page_level` — use `--embedder st_bge_small` if you want ~2 min on CPU):**
  ```powershell
  python run_experiment.py --chunker page_level --embedder ollama_bge_m3 --store sqlite --retriever hybrid_rrf --reranker none
  ```
- [ ] **T04 (`semantic` — sentence-similarity splitter):**
  ```powershell
  python run_experiment.py --chunker semantic --embedder ollama_bge_m3 --store sqlite --retriever hybrid_rrf --reranker none
  ```

---

### Benchmark 2: Embedding Models (`T05` – `T08`)
*Fixed: `recursive_500t` + `sqlite` + `dense` + `none`*

- [ ] **T05 (`all-MiniLM-L6-v2` — 384d, 256 tokens):**
  ```powershell
  python run_experiment.py --chunker recursive_500t --embedder st_minilm --store sqlite --retriever dense --reranker none
  ```
- [ ] **T06 (`BAAI/bge-small-en-v1.5` — 384d, 512 tokens):**
  ```powershell
  python run_experiment.py --chunker recursive_500t --embedder st_bge_small --store sqlite --retriever dense --reranker none
  ```
- [ ] **T07 (`BAAI/bge-m3` — 1024d, 8,192 tokens, multilingual):**
  ```powershell
  python run_experiment.py --chunker recursive_500t --embedder ollama_bge_m3 --store sqlite --retriever dense --reranker none
  ```
- [ ] **T08 *(Optional)* (`intfloat/multilingual-e5-base` — 768d, 512 tokens, multilingual):**
  ```powershell
  python run_experiment.py --chunker recursive_500t --embedder st_e5_base --store sqlite --retriever dense --reranker none
  ```

---

### Benchmark 3: Search Strategies & Financial Tokenization (`T09` – `T13`)
*Fixed: `recursive_500t` + `ollama_bge_m3` + `sqlite` + `none` (loads cached embeddings in `< 0.1 s`!)*

- [ ] **T09 (`dense` — `sqlite-vec` cosine only):** *(same as T07 — skip if already run)*
  ```powershell
  python run_experiment.py --chunker recursive_500t --embedder ollama_bge_m3 --store sqlite --retriever dense --reranker none
  ```
- [ ] **T10 (`bm25_std` — Python BM25 standard `[a-z0-9]+` tokenizer):**
  ```powershell
  python run_experiment.py --chunker recursive_500t --embedder ollama_bge_m3 --store sqlite --retriever bm25_std --reranker none
  ```
- [ ] **T11 (`bm25_fin` — Python BM25 refined financial tokenizer: `4200`, `neg_4890`, `10-k`, `non-gaap`):**
  ```powershell
  python run_experiment.py --chunker recursive_500t --embedder ollama_bge_m3 --store sqlite --retriever bm25_fin --reranker none
  ```
- [ ] **T12 (`sql_fts` — native SQLite `FTS5` `bm25()`):**
  ```powershell
  python run_experiment.py --chunker recursive_500t --embedder ollama_bge_m3 --store sqlite --retriever sql_fts --reranker none
  ```
- [ ] **T13 (`hybrid_rrf` — RRF `k=60` merging `sqlite-vec` Dense + `FTS5`):** *(same as T02)*
  ```powershell
  python run_experiment.py --chunker recursive_500t --embedder ollama_bge_m3 --store sqlite --retriever hybrid_rrf --reranker none
  ```

---

### Benchmark 4: Cross-Encoder Rerankers (`T14` – `T16`)
*Fixed: `recursive_500t` + `ollama_bge_m3` + `sqlite` + `hybrid_rrf`*

- [ ] **T14 (`none` — Stage-1 baseline):** *(same as T02)*
  ```powershell
  python run_experiment.py --chunker recursive_500t --embedder ollama_bge_m3 --store sqlite --retriever hybrid_rrf --reranker none
  ```
- [ ] **T15 (`minilm_reranker` — fast 22M CPU English baseline):**
  ```powershell
  python run_experiment.py --chunker recursive_500t --embedder ollama_bge_m3 --store sqlite --retriever hybrid_rrf --reranker minilm_reranker --device cpu
  ```
- [ ] **T16 (`bge_reranker_512` — target multilingual Cross-Encoder with `max_length=512`):**
  ```powershell
  python run_experiment.py --chunker recursive_500t --embedder ollama_bge_m3 --store sqlite --retriever hybrid_rrf --reranker bge_reranker_512 --device cpu
  ```

---

### Benchmark 5: Vector & Keyword Store Comparison — `SQLite` vs. `NumPy` vs. `pgvector` (`T17` – `T21`)
*Fixed: `recursive_500t` + `ollama_bge_m3` + `none` — compares your `sqlite-vec` runs (`T07`, `T12`, `T13`) against exact `numpy` and production `pgvector` HNSW!*

#### 5A. Exact In-Memory Baseline (`numpy`)
- [ ] **T17 (`numpy` + `dense` — exact cosine reference):**
  ```powershell
  python run_experiment.py --chunker recursive_500t --embedder ollama_bge_m3 --store numpy --retriever dense --reranker none
  ```
- [ ] **T18 (`numpy` + `hybrid_rrf` — exact cosine + Python BM25-fin):**
  ```powershell
  python run_experiment.py --chunker recursive_500t --embedder ollama_bge_m3 --store numpy --retriever hybrid_rrf --reranker none
  ```

#### 5B. Production PostgreSQL 17 + `pgvector` (requires `docker compose up -d postgres` & `pip install "psycopg[binary]" pgvector`)
- [ ] **T19 (`pgvector` + `dense` — HNSW cosine parity vs. `sqlite-vec` / `numpy`):**
  ```powershell
  python run_experiment.py --chunker recursive_500t --embedder ollama_bge_m3 --store pgvector --retriever dense --reranker none
  ```
- [ ] **T20 (`pgvector` + `sql_fts` — PostgreSQL `tsvector ('english')` + `websearch_to_tsquery`):**
  ```powershell
  python run_experiment.py --chunker recursive_500t --embedder ollama_bge_m3 --store pgvector --retriever sql_fts --reranker none
  ```
- [ ] **T21 (`pgvector` + `hybrid_rrf` — production `pgvector` HNSW + Postgres FTS via RRF):**
  ```powershell
  python run_experiment.py --chunker recursive_500t --embedder ollama_bge_m3 --store pgvector --retriever hybrid_rrf --reranker none
  ```

---

### Optional Stage 6: End-to-End `qwen3:8b` Generation Check (`T22`)
- [ ] **T22 (Full pipeline on `sqlite-vec` + local `qwen3:8b`, `think=false`, `temperature=0.0` on first 5 queries):**
  ```powershell
  python run_experiment.py --chunker recursive_500t --embedder ollama_bge_m3 --store sqlite --retriever hybrid_rrf --reranker bge_reranker_512 --generate qwen3:8b --generate-limit 5
  ```

---

## 5. Where Results Are Saved

- **Per-experiment detailed JSON:** `results/exp_<chunker>__<embedder>__<store>__<retriever>__<reranker>.json`
- **Auto-updated Advisor Leaderboard:** `results/experiments_summary.md` (every run appends a clean Markdown comparison row!)
- **Reusable Disk Cache:** `data/cache/` (chunks, `.npy` embeddings, and `.db` SQLite files)
