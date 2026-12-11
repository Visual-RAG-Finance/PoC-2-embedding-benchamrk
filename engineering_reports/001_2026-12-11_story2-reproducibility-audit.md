# Engineering Report 001 — Story 2 Benchmark Reproducibility Audit & Fixes

| Field | Value |
| :--- | :--- |
| **Report ID** | `001_2026-12-11_story2-reproducibility-audit` |
| **Date** | 2026-12-11 |
| **Branch** | `fix/story2-reproducibility` (from `origin/benchmarking-embedding-models` @ `debf467`) |
| **Scope** | Audit teammate's review of Pair B's Story 2 benchmark; implement reproducibility, provenance, explicit reranker scoring, page-collapsed metrics, and report corrections without overwriting baseline or running a full model benchmark. |
| **Status** | Completed & verified via lightweight unit tests (`4/4` passed) |

---

## 1. Executive Summary

A teammate's automated review flagged three major methodological defects in Pair B's Story 2 benchmark evidence: (1) missing full ranked results and run/cache provenance, (2) chunk-based metrics being compared against Pair C's page-based metrics, and (3) a post-run reranker score-conversion patch leaving the reported refusal threshold unvalidated. Every finding was verified directly in the codebase. We implemented corpus-fingerprinted caching, explicit provenance tracking, deterministic raw-logit → single-sigmoid reranker conversion, full ranked outputs, and page-collapsed evaluation metrics while preserving the original baseline files untouched and correcting unsupported claims in the Markdown reports.

---

## 2. System Design & Architecture Decisions

### 2.1 Commit Provenance Finding
- The teammate's prompt referenced commit `00729bde0c54885cbcac5765d21b4ef236c2a807` on `benchmarking-embedding-models`.
- Running `git fetch origin` followed by `git show --stat 00729bde0c54885cbcac5765d21b4ef236c2a807` confirmed `fatal: bad object` in `PoC-2-embedding-benchamrk.git`. The actual tip of `origin/benchmarking-embedding-models` is `debf467`. We branched `fix/story2-reproducibility` from `debf467` and documented this discrepancy transparently.

### 2.2 Key Architectural Choices
1. **Non-Destructive Baseline Preservation:** `run_story2_comparison.py` now writes to `--output-prefix story2_reproducible` by default so `results/story2_comparison_results.json` and `results/story2_per_query.csv` remain immutable historical evidence.
2. **SHA-256 Corpus & Chunk Fingerprinting (`pipeline/provenance.py`):**
   - Chunk caches are keyed and sidecar-validated by `corpus_fingerprint` (SHA-256 over sorted extracted JSONs + raw PDFs when present).
   - Embedding caches are keyed and sidecar-validated by `chunks_fingerprint` + `embedder.name` + `model_id` + `dim`.
   - Removed legacy silent reuse of `data/chunks.json` and `data/embeddings.npy` (previously checked only `arr.shape[0] == len(chunks)`).
3. **Explicit Reranker Score Conversion (`pipeline/rerankers.py`):**
   - Replaced `needs_sigmoid = any(s < 0.0 or s > 1.0 for s in raw)`—which silently broke whenever raw logits fell inside `[0, 1]`—with an explicit `score_mode` contract (`"raw_logit_sigmoid"` vs. `"already_probability"`).
   - `CrossEncoderReranker` forces raw logit output via `torch.nn.Identity()` and applies a single deterministic `sigmoid()`, returning both `normalized_score` and `raw_score`.
4. **Dual Chunk + Page Metric Evaluation (`pipeline/evaluator.py`):**
   - Retained explicitly prefixed chunk metrics (`chunk_hit1`, `chunk_hit5`, `chunk_hit20`, `chunk_mrr5`, `chunk_mrr10`) plus backward-compatible legacy aliases.
   - Added `collapse_ranked_pages()` using the documented rule **`first_occurrence_max_score`** (first occurrence of each unique `page_id` in score-descending chunk order).
   - Added `page_hit1`, `page_hit5`, `page_mrr5`, `page_recall5` (mean target-page Recall@5), and `page_complete_coverage5` across answerable `Q01–Q20`, with `Q21–Q24` isolated in `out_of_scope`.

---

## 3. Implementation Details

| File | Action | Purpose |
| :--- | :---: | :--- |
| [pipeline/provenance.py](file:///e:/Gen11-Y3-Capstone/PoC-2-embedding-benchamrk/pipeline/provenance.py) | Created | SHA-256 hashing for PDFs, extracted JSONs, queries, corpus/chunk fingerprints, git metadata, and installed package versions. |
| [pipeline/chunkers.py](file:///e:/Gen11-Y3-Capstone/PoC-2-embedding-benchamrk/pipeline/chunkers.py) | Modified | Added `load_or_build_chunks_with_meta()` with corpus-fingerprint cache keys and `.meta.json` validation; removed unsafe legacy cache reuse. |
| [pipeline/embedders.py](file:///e:/Gen11-Y3-Capstone/PoC-2-embedding-benchamrk/pipeline/embedders.py) | Modified | Added `model_id` attribute and chunk-fingerprint + model-identity validation in `load_or_build_embeddings()`. |
| [pipeline/rerankers.py](file:///e:/Gen11-Y3-Capstone/PoC-2-embedding-benchamrk/pipeline/rerankers.py) | Modified | Added `convert_reranker_scores()`, `rerank_with_raw()`, `score_conversion_metadata()`, and forced raw-logit output via `torch.nn.Identity()`. |
| [pipeline/evaluator.py](file:///e:/Gen11-Y3-Capstone/PoC-2-embedding-benchamrk/pipeline/evaluator.py) | Modified | Added `collapse_ranked_pages()`, full `ranked_results`/`ranked_pages` persistence, explicit chunk & page metrics, and separate `out_of_scope` summary. |
| [run_story2_comparison.py](file:///e:/Gen11-Y3-Capstone/PoC-2-embedding-benchamrk/run_story2_comparison.py) | Modified | Wired provenance, corpus-scoped SQLite key, explicit cached timing metadata, `rerank_with_raw()`, flat `*_rankings.csv` export, and non-destructive output prefix. |
| [STORY2_FINAL_BENCHMARK_REPORT.md](file:///e:/Gen11-Y3-Capstone/PoC-2-embedding-benchamrk/STORY2_FINAL_BENCHMARK_REPORT.md) | Modified | Preserved all baseline numbers while explicitly labelling chunk-based scope, earlier double-sigmoid baseline, cached timings, and untested OCR/GPU proposals. |
| [CAPSTONE_CROSS_STORY_COMPARISON_STORY2.md](file:///e:/Gen11-Y3-Capstone/PoC-2-embedding-benchamrk/CAPSTONE_CROSS_STORY_COMPARISON_STORY2.md) | Modified | Added chunk-vs-page comparison caveat, explicit cached latency labels, double-sigmoid disclosure, and marked OCR/GPU speedups as untested proposals. |
| [tests/test_reproducibility.py](file:///e:/Gen11-Y3-Capstone/PoC-2-embedding-benchamrk/tests/test_reproducibility.py) | Created | 4 lightweight unit tests validating reranker conversion, page collapse math, cache invalidation, and workspace provenance. |
| [PR_REPRODUCIBILITY_REPORT.md](file:///e:/Gen11-Y3-Capstone/PoC-2-embedding-benchamrk/PR_REPRODUCIBILITY_REPORT.md) | Created | Teammate-facing PR handoff report covering verified items, missing gaps, and smallest required rerun. |

---

## 4. Edge Cases & Error Handling

- **Raw PDFs absent:** `collect_pdf_provenance()` reports `status: "raw_pdfs_missing"` and `total_pages: None` rather than silently returning `0` or crashing.
- **Mutated corpus with identical chunk count:** `compute_chunks_fingerprint()` hashes `(chunk_id, content)` pairs so length-only collisions cannot reuse stale `.npy` embeddings.
- **Logits inside `[0.0, 1.0]`:** `convert_reranker_scores()` never inspects value ranges; invalid `score_mode` raises `ValueError` immediately.
- **CrossEncoder API variance across `sentence-transformers` versions:** Checks `inspect.signature` for `activation_fct` / `activation_fn` / `default_activation_function` and raises `RuntimeError` if raw-logit output cannot be guaranteed.
- **Multi-page ground truth (e.g., `Q02`):** Separates `page_hit5` (any target page found), `page_recall5` (fraction of target pages found), and `page_complete_coverage5` (all target pages found).

---

## 5. Verification & Evidence

| Check | Exact Command | Observed Result |
| :--- | :--- | :--- |
| **Unit tests** | `python -m unittest discover -s tests -v` | `Ran 4 tests in 0.801s — OK` |
| **Syntax check** | `python -m py_compile pipeline\provenance.py pipeline\chunkers.py pipeline\embedders.py pipeline\rerankers.py pipeline\evaluator.py run_story2_comparison.py` | Exit code `0` (clean) |
| **Baseline integrity** | `git status -s results/` | Empty (original baseline untouched) |
| **Workspace provenance** | `collect_run_provenance(...)` on current workspace | 7 extracted JSONs (`450` pages, `423` non-empty), `24` questions (`20` ans / `4` OOS), `raw_pdfs_status = "raw_pdfs_missing"`, `questions.sha256 = 0c47506d...6471`, `corpus_fingerprint = a724f3c4...1217` |

---

## 6. Limitations & Follow-Up (For Our Team)

1. **Need the 7 raw PDFs in `data/raw_pdfs/`** before running the reproducible rerun so PDF SHA-256 hashes and PDF page counts are verified directly.
2. **Need to run the single smallest rerun** (`run_story2_comparison.py --force-rebuild`) in the Python environment that has Ollama `bge-m3`, `torch`, `sentence-transformers`, and `sqlite-vec` installed (not run yet per teammate's instruction).
3. **For our academic paper later:** Once we expand to the 3-process architecture (Ingestion / Retrieval / Stage 6 `qwen3:4b`) and 30–35 queries, `pipeline/provenance.py` and the page-collapsed evaluator we just built will serve directly as the reproducibility foundation for the paper.
