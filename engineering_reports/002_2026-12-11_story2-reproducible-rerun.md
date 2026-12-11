# Engineering Report 002 — Story 2 Reproducible Benchmark Rerun Verification

| Field | Value |
| :--- | :--- |
| **Report ID** | `002_2026-12-11_story2-reproducible-rerun` |
| **Date** | 2026-12-11 |
| **Branch / Base Commit** | `fix/story2-reproducibility` (executed on `fdd8c99`) |
| **Scope** | Execute single smallest reproducible Story 2 rerun with all 7 raw PDFs present, verify provenance/hashes/metrics/OOS thresholds, and update teammate & cross-story reports. |
| **Status** | Completed (`exit code 0`, `32m 35s`) |

---

## 1. Executive Summary

Once the 7 raw financial PDFs (`450` pages total) were placed into `data/raw_pdfs/`, we executed the single reproducible Story 2 rerun (`--force-rebuild --output-prefix story2_reproducible`) using the Story 2 virtual environment and local Ollama (`bge-m3:latest`). The run completed cleanly in `32m 35s`, preserving the original baseline files untouched while generating complete Top-20 rankings, verified PDF SHA-256 hashes, page-collapsed metrics (`first_occurrence_max_score`), and freshly validated explicit single-sigmoid OOS refusal thresholds (`τ ∈ [0.20, 0.50]`).

---

## 2. System Design & Execution Configuration

- **Execution Environment:** `E:\Gen11-Y3-Capstone\VisualDocumentRAGAssistant\poc-embedding-models\.venv\Scripts\python.exe` (Python `3.13.5`, `sentence-transformers 6.3.0`, `torch 2.15.0`, `sqlite-vec 0.1.9`, `pdfplumber 0.11.11`).
- **Command:**
  ```powershell
  run_story2_comparison.py --chunker recursive_500t --embedder ollama_bge_m3 --store sqlite --reranker bge_reranker_512 --device cpu --force-rebuild --output-prefix story2_reproducible
  ```
- **Cache Safety:** `--force-rebuild` built fresh corpus-fingerprinted caches (`238fd70c456e` for chunks/SQLite, `9aa0e872a09f` for embeddings).

---

## 3. Verified Empirical Findings

1. **Raw PDF Provenance (`status = "verified"`):** All 7 PDFs hashed via SHA-256 and verified to total **450 pages** via `pdfplumber` (`136 + 71 + 21 + 4 + 35 + 128 + 55 = 450`).
2. **Chunk-Based vs. Page-Collapsed Metrics (`Q01–Q20`):**
   - `dense`: `Page Hit@1 = 65.0%`, `Page Hit@5 = 75.0%`, `Page MRR@5 = 0.700`, `Page Mean Recall@5 = 75.0%`, `Page Complete Coverage@5 = 75.0%`.
   - `hybrid_reranked`: `Page Hit@1 = 55.0%`, `Page Hit@5 = 70.0%`, `Page MRR@5 = 0.617`, `Page Mean Recall@5 = 67.5%`, `Page Complete Coverage@5 = 65.0%`.
   - **Key Insight Caught by Page-Collapsed Audit:** Multi-page query `Q02` (`p14` & `p18`) had 1 of 2 target pages in Top-5 under `hybrid_reranked`, revealing a `5.0%` gap between `Page Hit@5` (`70.0%`) and `Page Complete Coverage@5` (`65.0%`) that chunk-only `Hit@5` previously hid.
3. **Validated Explicit `raw_logit_sigmoid` Thresholds (`Q21–Q24` Separate):**
   - `Q21` (Tesla): logit `-1.5406` → `0.1764`
   - `Q23` (NVIDIA FY25): logit `-3.2883` → `0.0360`
   - `Q22` (MSCI FY26 forecast): logit `+3.3540` → `0.9662`
   - `Q24` (El Paso FY25): logit `+7.0739` → `0.9992`
   - Optimal Gate 1 band on current code: **`τ ∈ [0.20, 0.50]`** → `2/4 (50.0%)` OOS refusal, `1/20 (5.0%)` false refusal (`Q15` zero-text scan).
4. **Hardware & Latency:**
   - Index build: `0.32s` chunk + `1,184.59s` (`19.74 min`, `0.75 ch/s`) CPU `bge-m3` + `0.351s` SQLite (`6.03 MB` disk, `0.212 GB` peak RAM).
   - Reranker peak RAM: `3.072 GB` (`0.0 GB` VRAM), `27.75s/query` avg (`cached` Stage-1 + CPU `max_length=512` rerank).

---

## 4. Verification & Artifact Integrity

- **Generated artifacts:**
  - [results/story2_reproducible_results.json](file:///e:/Gen11-Y3-Capstone/PoC-2-embedding-benchamrk/results/story2_reproducible_results.json)
  - [results/story2_reproducible_per_query.csv](file:///e:/Gen11-Y3-Capstone/PoC-2-embedding-benchamrk/results/story2_reproducible_per_query.csv)
  - [results/story2_reproducible_rankings.csv](file:///e:/Gen11-Y3-Capstone/PoC-2-embedding-benchamrk/results/story2_reproducible_rankings.csv)
- **Original baseline files:** `results/story2_comparison_results.json` and `results/story2_per_query.csv` remain untouched.
- **Reports updated:** [PR_REPRODUCIBILITY_REPORT.md](file:///e:/Gen11-Y3-Capstone/PoC-2-embedding-benchamrk/PR_REPRODUCIBILITY_REPORT.md), [STORY2_FINAL_BENCHMARK_REPORT.md](file:///e:/Gen11-Y3-Capstone/PoC-2-embedding-benchamrk/STORY2_FINAL_BENCHMARK_REPORT.md), [CAPSTONE_CROSS_STORY_COMPARISON_STORY2.md](file:///e:/Gen11-Y3-Capstone/PoC-2-embedding-benchamrk/CAPSTONE_CROSS_STORY_COMPARISON_STORY2.md).
