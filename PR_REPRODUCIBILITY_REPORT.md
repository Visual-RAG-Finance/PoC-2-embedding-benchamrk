# Story 2 (Pair B) — Reproducibility Audit & Verified Rerun Report

**Branch:** `fix/story2-reproducibility`  
**Base Branch / Commit:** `origin/benchmarking-embedding-models` (`debf467e58e5245cabe06703ef540f11206ee3fe`)  
**Rerun Executed On Commit:** `fdd8c993e696e806a41150f930269cba841e8d2d` (`fix/story2-reproducibility`)  
**Date:** 2026-12-11  
**Status:** Reproducible rerun **completed and verified** (`exit code 0`, `32m 35s` on CPU); original baseline preserved untouched; PR ready for review (not merged).

> **Commit Hash Verification Note:** Commit `00729bde0c54885cbcac5765d21b4ef236c2a807` does **not** exist in `Visual-RAG-Finance/PoC-2-embedding-benchamrk.git` even after `git fetch origin` (`fatal: bad object`). The latest commit on `origin/benchmarking-embedding-models` is `debf467` (*"Story 2: 450-page shared benchmark, modular RAG pipeline, and docs"*), merged into `main` at `7e4b263`. This PR is branched directly from `origin/benchmarking-embedding-models` (`debf467`).

---

## 1. Original Baseline Preservation

The original baseline files remain **byte-for-byte untouched**:
- `results/story2_comparison_results.json`
- `results/story2_per_query.csv`

All new reproducible evidence is saved separately:
- `results/story2_reproducible_results.json` (full provenance, chunk & page metrics, threshold sweep, and complete Top-20 rankings)
- `results/story2_reproducible_per_query.csv` (per-query chunk ranks, page ranks, raw logits, single-sigmoid scores, latencies)
- `results/story2_reproducible_rankings.csv` (flat table of every `(strategy, query_id, rank, chunk_id, document, page_id, score, raw_score)`)

---

## 2. Verified Run Provenance

| Field | Verified Value |
| :--- | :--- |
| **Command** | `run_story2_comparison.py --chunker recursive_500t --embedder ollama_bge_m3 --store sqlite --reranker bge_reranker_512 --device cpu --force-rebuild --output-prefix story2_reproducible` |
| **Git Commit / Branch** | `fdd8c993e696e806a41150f930269cba841e8d2d` (`fix/story2-reproducibility`) |
| **Python & Packages** | Python `3.13.5` · `numpy 2.5.5` · `pdfplumber 0.11.11` · `psutil 7.2.2` · `requests 2.34.2` · `sentence-transformers 6.3.0` · `sqlite-vec 0.1.9` · `torch 2.15.0` · `transformers 5.26.0` |
| **Models** | Embedder: `bge-m3:latest` (1024-dim, Ollama) · Reranker: `BAAI/bge-reranker-v2-m3` (`max_length=512`, `score_mode=raw_logit_sigmoid`) |
| **Corpus Fingerprint** | `238fd70c456e12b483a48b12ed6e4084af21607d46f9ff338708c6a2d619ce93` |
| **Chunks Fingerprint** | `9aa0e872a09f3b96685a6227f59ec8e6c2ba55e034f5f43c7e5948b42d0641c1` (`884` chunks) |
| **Questions File SHA-256** | `0c47506d080a489adb0d9e63a9b4e3633adc479ed08a93116c760c9bc56a6471` (`24` total: `20` answerable `Q01–Q20`, `4` OOS `Q21–Q24`) |
| **Cache Status** | `--force-rebuild`: `chunks_cached=False`, `embeddings_cached=False`, `store_rebuilt=True`, `hybrid_query_embedding_cached=True` |
| **Hardware & Memory** | 12 logical cores (`i5-13420H`), `15.6 GB` RAM, `device=cpu` · Index peak: `0.212 GB` RAM (`0.0 GB` VRAM), `6.03 MB` SQLite disk · Rerank peak: `3.072 GB` RAM (`0.0 GB` VRAM) |
| **Indexing Timings** | Chunking: `0.32s` · Bulk CPU embedding (`884` chunks): `1,184.59s` (`0.75 chunks/s`) · SQLite index: `0.351s` |

### Verified Raw PDF SHA-256 Hashes & Page Counts (`7` PDFs, `450` Total Pages)

| PDF Filename | Pages (`pdfplumber`) | Bytes | SHA-256 |
| :--- | :---: | ---: | :--- |
| `2024-Annual-Comprehensive-Financial-Report.pdf` | 136 | 4,226,917 | `951fa11812f5b69b502ad905c559395c76aee110a3b3fe2e35157c32506f6341` |
| `2025032701037.pdf` | 71 | 296,731 | `baed587307e00089d058c8f83e21e3482be415385c11b194bf6937a7638e92b7` |
| `Annual-Audit-Report-2023-2024.pdf` | 21 | 7,196,339 | `3d9e2a59bf6f10b3cbd150a2bd34e3212455a57bd65cf4960cbfaea16bfffc76` |
| `FY24_Q4_Consolidated_Financial_Statements.pdf` | 4 | 4,919,216 | `af9646018330484238d357f1168ae74194fd768f4ea9921e4b2828c88309320c` |
| `MSC_General_Investor_Presentation_Fiscal_2024_Q4.pdf` | 35 | 2,088,220 | `32bf1cd224fbeaf3eeb4cef040d68cf219178cc1b2f29fb799c22241e790ad43` |
| `MSCI 2024 Annual Report.pdf` | 128 | 2,724,794 | `bd7b5112b56b0215279e10fb672e43980e2f6f1c65f00c133ab0081992d1a2b3` |
| `P1648071cc8a050af18c651fbf05a712e93.pdf` | 55 | 30,648,272 | `a484412a657a75b09fa44ab6cd987cdc76b3ad5b8c332a136ea27213ee5aa332` |
| **Total** | **450** | — | `raw_pdfs.status = "verified"` |

---

## 3. Verified Retrieval Results (`Q01–Q20` Answerable)

### 3.1 Chunk-Based Metrics (Explicitly Labelled)

| Strategy | Chunk Hit@1 | Chunk Hit@5 | Chunk Hit@20 | Chunk MRR@5 | Chunk MRR@10 | Avg ms | Timing Scope |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | :--- |
| `dense` | **65.0%** (`13/20`) | **75.0%** (`15/20`) | 75.0% | **0.700** | **0.700** | 2,267.1 | Uncached query embed + vector search |
| `bm25_std` | 50.0% (`10/20`) | 65.0% (`13/20`) | 70.0% | 0.567 | 0.574 | 2.1 | Uncached lexical search |
| `bm25_fin` | 50.0% (`10/20`) | 65.0% (`13/20`) | 70.0% | 0.567 | 0.567 | 1.9 | Uncached lexical search |
| `hybrid_rrf` | **65.0%** (`13/20`) | 65.0% (`13/20`) | **75.0%** | 0.650 | 0.665 | 7.8 | **Cached** query vector reused from `dense` |
| `hybrid_reranked` | 55.0% (`11/20`) | 70.0% (`14/20`) | **75.0%** | 0.617 | 0.617 | 27,745.2 | **Cached** Stage-1 hybrid + CPU rerank |

### 3.2 Page-Based Metrics (Collapsed Rule: `first_occurrence_max_score`)

Duplicate page chunks are collapsed by retaining the first (highest-scoring) appearance of each unique `page_id` (`<stem>::p<page>`):

| Strategy | Page Hit@1 | Page Hit@5 | Page MRR@5 | Page Mean Recall@5 | Page Complete Coverage@5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `dense` | **65.0%** (`13/20`) | **75.0%** (`15/20`) | **0.700** | **75.0%** | **75.0%** (`15/20`) |
| `bm25_std` | 50.0% (`10/20`) | 65.0% (`13/20`) | 0.567 | 62.5% | 60.0% (`12/20`) |
| `bm25_fin` | 50.0% (`10/20`) | 65.0% (`13/20`) | 0.567 | 62.5% | 60.0% (`12/20`) |
| `hybrid_rrf` | **65.0%** (`13/20`) | 65.0% (`13/20`) | 0.650 | 65.0% | 65.0% (`13/20`) |
| `hybrid_reranked` | 55.0% (`11/20`) | 70.0% (`14/20`) | 0.617 | 67.5% | 65.0% (`13/20`) |

*Multi-page target diagnostic:* On `Q02` (`digital_prose`, 2 target pages: `p14` and `p18`), `hybrid_reranked` retrieved 1 of 2 target pages in Top-5 unique pages (`page_mean_recall5 = 0.875`, `page_complete_coverage5 = 0.75` for `digital_prose`), pulling overall `hybrid_reranked` `Page Complete Coverage@5` to `65.0%` (`13/20`), whereas `dense` achieved `75.0%` (`15/20`) on both `Page Mean Recall@5` and `Page Complete Coverage@5`.

---

## 4. Validated Out-of-Scope Evaluation (`Q21–Q24` Separate, Explicit `raw_logit_sigmoid`)

`CrossEncoderReranker` forced raw-logit output via `torch.nn.Identity()` and applied a single deterministic sigmoid into `[0.0, 1.0]`.

### 4.1 Per-Query OOS Scores (`Q21–Q24`)

| Query ID | Top-1 Page Retrieved | Raw Logit (`raw_score`) | Single-Sigmoid (`score`) | Behavior |
| :---: | :--- | :---: | :---: | :--- |
| `Q21` | `MSCI 2024 Annual Report::p110` | `-1.540641` | `0.176442` | Missing entity (Tesla) — low score, blocked at `τ ≥ 0.20` |
| `Q22` | `MSCI 2024 Annual Report::p99` | `+3.353967` | `0.966235` | Same-entity forecast trap (MSCI FY26) — passes Gate 1 |
| `Q23` | `MSCI 2024 Annual Report::p3` | `-3.288262` | `0.035976` | Missing entity (NVIDIA FY25) — low score, blocked at `τ ≥ 0.10` |
| `Q24` | `2024-Annual-Comprehensive-Financial-Report::p71` | `+7.073896` | `0.999154` | Same-entity year trap (El Paso FY25) — passes Gate 1 |

### 4.2 Validated Threshold Sweep (`Q21–Q24` vs. `Q01–Q20`)

| `MIN_RELEVANCE_SCORE` (`τ`) | OOS Refusal (`Q21–Q24`) | Answerable False Refusal (`Q01–Q20`) |
| :---: | :---: | :---: |
| `0.10` | `1/4` (`25.0%`) | `1/20` (`5.0%`) |
| **`0.20`** | **`2/4` (`50.0%`)** | **`1/20` (`5.0%`)** *(zero-text `Q15` only)* |
| **`0.30`** | **`2/4` (`50.0%`)** | **`1/20` (`5.0%`)** *(zero-text `Q15` only)* |
| **`0.40`** | **`2/4` (`50.0%`)** | **`1/20` (`5.0%`)** *(zero-text `Q15` only)* |
| **`0.50`** | **`2/4` (`50.0%`)** | **`1/20` (`5.0%`)** *(zero-text `Q15` only)* |
| `0.60` | `2/4` (`50.0%`) | `2/20` (`10.0%`) |
| `0.70` | `2/4` (`50.0%`) | `4/20` (`20.0%`) |

*Answerable score distribution (`Q01–Q20`):* median `0.9914`, minimum `0.00018` (`Q15`, blank scanned page).

---

## 5. What Is Verified vs. What Remains Open

### Verified
- All 4 lightweight unit tests in `tests/test_reproducibility.py` pass (`0.801s`).
- Original baseline files (`results/story2_comparison_results.json`, `results/story2_per_query.csv`) remain completely untouched.
- Full reproducible rerun completed (`exit code 0`), producing verified PDF SHA-256 hashes & page counts (`7` PDFs, `450` pages), complete Top-20 rankings, chunk-based & page-collapsed metrics, and freshly validated explicit single-sigmoid thresholds (`0.20–0.50`).

### Remaining Minor Notes (Transparent Disclosures)
1. **Commit `00729bde...` cross-check:** Confirm with the team whether `00729bde0c54885cbcac5765d21b4ef236c2a807` belongs to a different repository (e.g., `VisualDocumentRAGAssistant`).
2. **Cached Hybrid RRF timing:** `hybrid_rrf` (`7.8 ms`) and `hybrid_reranked` (`27,745.2 ms`) reused the in-process cached query vector from `dense` (`2,267.1 ms`); explicitly flagged in `timing_meta`.
3. **Untested proposals:** OCR integration (`Docling + Tesseract`) and GPU (`fp16`) reranker/embedding latency remain explicitly marked as untested proposals.
