# Story 2 (Pair B) — Reproducibility Audit & PR Handoff Report

**Branch:** `fix/story2-reproducibility`  
**Base Branch / Commit:** `origin/benchmarking-embedding-models` (`debf467e58e5245cabe06703ef540f11206ee3fe`)  
**Date:** 2026-12-11  
**Status:** Code & report fixes verified via lightweight unit tests; **no full model benchmark rerun started and PR not merged**.

> **Commit Hash Verification Note:** Commit `00729bde0c54885cbcac5765d21b4ef236c2a807` does **not** exist in `Visual-RAG-Finance/PoC-2-embedding-benchamrk.git` even after `git fetch origin` (`fatal: bad object`). The latest commit on `origin/benchmarking-embedding-models` is `debf467` (*"Story 2: 450-page shared benchmark, modular RAG pipeline, and docs"*), which was merged into `main` at `7e4b263`. This PR is branched directly from `origin/benchmarking-embedding-models` (`debf467`).

---

## 1. Original Baseline Preservation

The original baseline files are preserved **byte-for-byte untouched**:
- `results/story2_comparison_results.json`
- `results/story2_per_query.csv`

All original baseline numbers (including failures and lower scores) remain intact in `STORY2_FINAL_BENCHMARK_REPORT.md` and `CAPSTONE_CROSS_STORY_COMPARISON_STORY2.md`. New runs of `run_story2_comparison.py` default to `--output-prefix story2_reproducible` so they never overwrite the preserved baseline.

---

## 2. Summary of Changes Implemented (Items 1–5)

| Requirement | Implementation | Key Files |
| :--- | :--- | :--- |
| **1. Complete ranked results** | `grade_query()` now persists complete `ranked_results` (`rank`, `chunk_id`, `document`, `page_id`, `score`, `raw_score`) and collapsed `ranked_pages` per question and strategy. `run_story2_comparison.py` also exports a flat `results/<prefix>_rankings.csv`. | `pipeline/evaluator.py`, `run_story2_comparison.py` |
| **2. Run provenance & corpus-safe caching** | Added `pipeline/provenance.py` capturing git commit/branch/dirty state, CLI command, Python & package versions, model IDs, PDF SHA-256 hashes & page counts, extracted JSON SHA-256 hashes & page counts, `test_queries.json` SHA-256 hash, and cache status. Chunk, embedding, and SQLite caches are now keyed and validated by SHA-256 corpus/chunk fingerprints (legacy silent reuse removed). | `pipeline/provenance.py`, `pipeline/chunkers.py`, `pipeline/embedders.py`, `run_story2_comparison.py` |
| **3. Chunk-based vs. page-based metrics** | Chunk-based metrics are explicitly prefixed (`chunk_hit1`, `chunk_hit5`, `chunk_hit20`, `chunk_mrr5`, `chunk_mrr10`). Added page-based metrics using the documented rule **`first_occurrence_max_score`** (retaining the highest-ranked appearance of each unique `page_id`) reporting `page_hit1`, `page_hit5`, `page_mrr5`, `page_mean_recall5`, and `page_complete_coverage5` across `Q01–Q20`. `Q21–Q24` are evaluated strictly separately in `out_of_scope`. | `pipeline/evaluator.py`, `run_story2_comparison.py` |
| **4. Explicit reranker score conversion** | Removed the numeric-range heuristic (`any(s < 0 or s > 1)`). `CrossEncoderReranker` now enforces raw-logit output via `torch.nn.Identity()` and applies a single explicit `sigmoid()` (`score_mode="raw_logit_sigmoid"`), saving both `raw_score` and `score`. Earlier threshold results in reports are explicitly labelled as **earlier double-sigmoid baseline**; current-code thresholds are marked **unvalidated**. | `pipeline/rerankers.py`, `STORY2_FINAL_BENCHMARK_REPORT.md`, `CAPSTONE_CROSS_STORY_COMPARISON_STORY2.md` |
| **5. Cached timings & untested proposals** | `Hybrid RRF` (`8.3 ms`) and `Hybrid + Reranked` (`29,418.8 ms`) are explicitly labelled as reusing the cached query vector from `Dense`. OCR recovery and GPU `fp16` latency/indexing claims are explicitly labelled as **untested proposals**, and cross-story chunk-vs-page caveats were added. | `run_story2_comparison.py`, `STORY2_FINAL_BENCHMARK_REPORT.md`, `CAPSTONE_CROSS_STORY_COMPARISON_STORY2.md` |

---

## 3. What Is Verified (Lightweight Checks Executed)

Executed in local Python without downloading or running heavy models:

1. **Unit test suite (`python -m unittest discover -s tests -v`):** **4/4 passed** (`0.801s`):
   - `test_explicit_reranker_score_conversion_never_guesses_from_range` — verified logits inside `[0.0, 1.0]` still receive explicit sigmoid under `raw_logit_sigmoid`, and invalid modes fail fast.
   - `test_complete_rankings_and_page_collapse_metrics` — verified complete ranked output schema, duplicate-page collapsing (`first_occurrence_max_score`), single-page and multi-page `Hit@1`, `Hit@5`, `MRR@5`, `mean Recall@5`, `complete coverage@5`, and strict separation of `Q21–Q24`.
   - `test_corpus_fingerprint_prevents_silent_cache_reuse` — verified mutating extracted text (even with identical chunk count) invalidates both chunk and embedding caches.
   - `test_workspace_provenance_integrity` — verified real workspace provenance collection.
2. **Syntax check (`python -m py_compile ...`):** Passed with exit code `0`.
3. **Baseline immutability (`git status -s results/`):** Clean (zero changes to original baseline files).
4. **Verified Workspace Provenance Facts:**
   - `data/extracted/`: **7 JSON files**, **450 total pages**, **423 non-empty pages** (`27` zero-text pages).
   - `corpus_fingerprint` (extracted corpus): `a724f3c45e820f592eb53d3df54107fd4924a3f7db45549f1111ce6055001217`
   - `data/test_queries.json` SHA-256: `0c47506d080a489adb0d9e63a9b4e3633adc479ed08a93116c760c9bc56a6471` (`24` total: `20` answerable `Q01–Q20`, `4` OOS `Q21–Q24`).

---

## 4. What Remains Missing (Honest Gaps)

1. **Raw PDF SHA-256 Hashes & PDF Page Counts:** `data/raw_pdfs/` currently contains only `.gitkeep` (`raw_pdfs.status = "raw_pdfs_missing"`). The 7 original PDFs must be placed in `data/raw_pdfs/` before the rerun so `provenance.corpus.raw_pdfs` hashes and counts them directly.
2. **Complete Ranked Results & Page-Collapsed Metrics (`Q01–Q20`):** Because the original baseline JSON discarded the full Top-20 chunk lists, page-collapsed metrics (`page_hit1`, `page_hit5`, `page_mrr5`, `page_mean_recall5`, `page_complete_coverage5`) cannot be reconstructed retroactively from `results/story2_comparison_results.json`.
3. **Fresh Reranker Threshold Validation (`Q21–Q24` vs. `Q01–Q20`):** The saved threshold sweep came from the earlier double-sigmoid code. Thresholds under the current explicit `raw_logit_sigmoid` implementation have not been run yet.
4. **Standalone Uncached Hybrid RRF Timing:** Current `RetrieverRunner` caches query vectors across strategies in-process (explicitly flagged in `timing_meta`).
5. **Commit `00729bde...` Cross-Check:** Confirm with Pair C/team whether `00729bde0c54885cbcac5765d21b4ef236c2a807` belongs to a different repository (e.g., `VisualDocumentRAGAssistant`).

---

## 5. Smallest Rerun Needed to Close All Gaps

Once the **7 raw PDFs** are placed in `data/raw_pdfs/` and the Python environment with Ollama (`bge-m3:latest`), `sentence-transformers`, `torch`, and `sqlite-vec` is active, a **single run** of the existing Story 2 configuration closes items 1–4 simultaneously:

```bash
python run_story2_comparison.py \
  --chunker recursive_500t \
  --embedder ollama_bge_m3 \
  --store sqlite \
  --reranker bge_reranker_512 \
  --device cpu \
  --force-rebuild \
  --output-prefix story2_reproducible
```

This single run will:
- Hash all 7 raw PDFs + 7 extracted JSONs + `test_queries.json` and log full git/package/model provenance.
- Rebuild corpus-fingerprinted caches cleanly (`--force-rebuild`) with zero stale-cache risk.
- Save complete Top-20 rankings (`results/story2_reproducible_rankings.csv` and `results/story2_reproducible_results.json`).
- Compute both chunk-based and page-collapsed metrics (`Hit@1`, `Hit@5`, `MRR@5`, `Mean Recall@5`, `Complete Coverage@5`) on `Q01–Q20`.
- Validate `MIN_RELEVANCE_SCORE` on `Q21–Q24` vs. `Q01–Q20` using explicit raw-logit → single-sigmoid scores.
- Leave the original baseline (`results/story2_comparison_results.json`, `results/story2_per_query.csv`) untouched.
