# Story 2 (Pair B) — Hybrid Retrieval & Embedding PoC Benchmark Report

**Project:** Finance Visual Document RAG Assistant (Group 24 — Capstone I)  
**Track:** Story 2 — Hybrid Retrieval (`BGE-M3` Dense + `BM25 / SQLite FTS5` + `RRF` + `bge-reranker-v2-m3` + `MIN_RELEVANCE_SCORE`)  
**Authors (Pair B):** Seu PuthPissoth, Yeat David  
**Date:** 9 December 2026  

> **Scope, Baseline & Audit Note:** All experiments ran **100% locally** with zero cloud API calls on public financial PDFs. **SQL RBAC** (document ownership, company-wide vs. restricted visibility, user/group grants, and personal collection scoping) is **deferred to the backend build** (see [docs/diagrams/DATABASE.md](../docs/diagrams/DATABASE.md)).
>
> **Important Reproducibility Disclaimers (Original Baseline + Verified Reproducible Rerun):**
> - Original baseline files ([results/story2_comparison_results.json](../results/story2_comparison_results.json) and [results/story2_per_query.csv](../results/story2_per_query.csv)) are preserved **byte-for-byte untouched**, including failures and lower scores (chunk-based metrics & earlier double-sigmoid reranker).
> - A fresh reproducible rerun (`results/story2_reproducible_results.json`, `results/story2_reproducible_per_query.csv`, `results/story2_reproducible_rankings.csv`) was executed on commit `fdd8c99` with verified raw PDF SHA-256 hashes (`7` PDFs, `450` pages), complete Top-20 rankings, **page-collapsed metrics** (`first_occurrence_max_score`), and **explicit raw-logit → single-sigmoid reranker conversion**.
> - All **OCR integration** and **GPU (`fp16`) speed** remarks below remain **untested proposals**, not measured results.

---

## 1. Executive Summary

To validate the retrieval backbone of our on-premise Finance Visual Document RAG Assistant, we evaluated a complete local text-and-table retrieval pipeline (`pdfplumber` → `recursive_500t` chunking → `BAAI/bge-m3` dense embeddings → `sqlite-vec` + `FTS5` / `BM25` → `RRF (k=60)` → `BAAI/bge-reranker-v2-m3`) on our team's **shared 450-page, 7-PDF financial corpus and 24 shared questions (`Q01–Q24`)**, supplemented by a dedicated **financial tokenization edge-case ablation** (`4,200`, `(1,240)`, `(4,890)`, `10-K`, `FY2024`).

### Key Takeaways
1. **Strong Digital Retrieval at Minimal Storage Cost (Chunk-Based Baseline):** On digital pages in the original chunk-based baseline, Story 2 achieved **`100%` Chunk Hit@5 on `digital_prose` (`4/4`)**, **`100%` Chunk Hit@5 on `visual_chart` slides (`5/5`)**, and **`75%` Chunk Hit@5 on `complex_table` (`3/4`)**—using only **`6.03 MB`** of disk space (`13.8×` smaller than Story 3's `83.02 MB` `ColQwen2` visual index).
2. **Zero-Text Scanned Pages Hit a Hard Ceiling Without OCR:** Overall **Chunk `Hit@5`** (`70.0%` Hybrid+Reranked, `75.0%` Dense) hit a ceiling of `75%` (`15/20`) because `pdfplumber` has **no OCR**—missing `Q14, Q15, Q17, Q20` on zero-text scanned PDFs and `Q08` on a rasterized table slide. *(Untested proposal: pairing Story 1's Docling + Tesseract OCR with Story 2 retrieval is hypothesized to recover scanned pages, but has not been measured end-to-end here.)*
3. **Two-Gate Grounding Motivation (Earlier Double-Sigmoid Run):** Under the **earlier double-sigmoid implementation**, the score gate blocked **missing-entity** out-of-scope questions (`Q21` Tesla, `Q23` NVIDIA FY25 — `50%` OOS refusal with `5%` false refusal on zero-text `Q15`), while **same-entity year/forecast traps** (`Q22` MSCI FY2026 forecast, `Q24` El Paso FY2025) passed through—motivating **both** `MIN_RELEVANCE_SCORE` *and* LLM `NOT_COVERED` prompt gating. *Fresh threshold validation on the current explicit single-sigmoid code is still required.*
4. **Hardware Reality Check (Measured on CPU-Only Laptop):** Peak RAM stayed modest (**`3.15 GB`** for `bge-reranker-v2-m3`, `0.0 GB` VRAM), fitting a 16 GB laptop easily. However, measured CPU bulk embedding (`18.6 min` for 884 chunks) and measured CPU reranking (`29.4 s/query` at `max_length=512`) show that CPU-only synchronous serving is too slow; async ingestion and GPU (`fp16`) serving are **untested proposals** for production.

---

## 2. System Architecture & Evaluation Methodology

### 2.1 Pipeline Evaluated

```mermaid
flowchart LR
    PDF["7 Shared Financial PDFs<br/>(450 Pages)"] --> EXT["pdfplumber Extraction<br/>(Text + Markdown Tables)"]
    EXT --> CH["recursive_500t Chunker<br/>(884 Chunks · Company/Page Headers)"]
    CH --> EMB["BAAI/bge-m3 (Ollama)<br/>(1024-dim L2-Normalized)"]
    EMB --> ST[("SQLite Store (6.03 MB)<br/>sqlite-vec + FTS5 BM25")]
    Q["24 Shared Questions<br/>(Q01-Q24)"] --> RET["Stage 1: Dense / BM25 / Hybrid RRF<br/>(Top-20 Candidates)"]
    ST --> RET
    RET --> RR["Stage 2: bge-reranker-v2-m3<br/>(max_length=512 -> Top-5)"]
    RR --> GATE{"Top-1 Score >=<br/>MIN_RELEVANCE_SCORE?"}
    GATE -->|Yes| OUT["Top-5 Cited Pages"]
    GATE -->|No| REF["NOT_COVERED Refusal"]
```

### 2.2 Hardware Environment
- **Test Machine (Tier C — CPU-Only):** `13th Gen Intel(R) Core(TM) i5-13420H` (12 logical cores) · `15.6 GB` usable RAM (`16 GB` installed) · `Intel(R) UHD Graphics` (`0 GB` discrete VRAM).
- **Models:** `bge-m3:latest` (via local Ollama) and `BAAI/bge-reranker-v2-m3` (via `sentence-transformers` `CrossEncoder`, `fp32`, `max_length=512`, `batch_size=8`).

### 2.3 Metric Definitions (Plain Language)
- **`Hit@1`:** % of answerable queries where the exact expected page is ranked **#1**.
- **`Hit@5 / Recall@5`:** % of answerable queries where the expected page appears in **Top 5** (the context window sent to `Qwen3`).
- **`Hit@20`:** % of answerable queries where the expected page enters the **Top-20** shortlist inspected by the reranker.
- **`MRR@10` (Mean Reciprocal Rank):** Average `1 / rank` of the first correct page (`1.00` = always #1, `0.50` = average #2).
- **`Co@1` (Top-1 Document/Company Accuracy):** % of queries where Rank #1 comes from the right organization's PDF.
- **`OOS Refusal` (`Q21–Q24`):** % of out-of-scope questions blocked by `MIN_RELEVANCE_SCORE`.

---

## 3. Main Results: 450-Page Shared Corpus (`Q01–Q24`)

Verifiable raw outputs: [results/story2_comparison_results.json](results/story2_comparison_results.json) and [results/story2_per_query.csv](results/story2_per_query.csv).

### 3.1 Overall Strategy Comparison (`Q01–Q20`, 20 Answerable Questions — Preserved Chunk-Based Baseline)

> **Metric Scope:** All values below are **chunk-based** (from `results/story2_comparison_results.json`, where multiple chunks from one page occupy separate ranks). **Page-based** metrics (`Hit@1`, `Hit@5`, `MRR@5`, mean target-page `Recall@5`, complete target-page `Coverage@5` collapsed via `first_occurrence_max_score`) are implemented in `pipeline/evaluator.py` and await a fresh rerun.

| Strategy | Chunk Hit@1 | Chunk Hit@5 | Chunk Hit@20 | Chunk MRR@10 | Co@1 | Avg Latency | Timing Scope |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Standalone Dense (`BGE-M3` + `sqlite-vec`)** | **65.0%** (`13/20`) | **75.0%** (`15/20`) | 75.0% | **0.700** | 85.0% | 2,256.6 ms | Uncached query embed + vector search |
| **Standalone BM25 (`standard` tokenizer)** | 50.0% (`10/20`) | 65.0% (`13/20`) | 70.0% | 0.574 | 85.0% | **2.4 ms** | Uncached lexical search |
| **Standalone BM25 (`financial` tokenizer)** | 50.0% (`10/20`) | 65.0% (`13/20`) | 70.0% | 0.567 | 85.0% | 3.0 ms | Uncached lexical search |
| **Hybrid RRF (`k=60`, `sqlite-vec` + `FTS5`)** | **65.0%** (`13/20`) | 65.0% (`13/20`) | **75.0%** | 0.665 | 85.0% | 8.3 ms* | **Cached** query vector reused from Dense |
| **Hybrid + Reranked (`bge-reranker-v2-m3`, CPU)** | 55.0% (`11/20`) | 70.0% (`14/20`) | **75.0%** | 0.617 | 85.0% | 29,418.8 ms* | **Cached** Stage-1 hybrid + CPU rerank |

*\*Cached timing disclosure: `Hybrid RRF` (`8.3 ms`) and `Hybrid + Reranked` (`29,418.8 ms`) reused the in-process cached query vector from the `Dense` step (`2,256.6 ms` avg). Uncached end-to-end Hybrid RRF / Hybrid+Reranked latency on CPU was not timed standalone and would add the query-embedding cost.*

### 3.1b Verified Page-Based Metrics (`Q01–Q20`, Reproducible Rerun `results/story2_reproducible_results.json`)

Collapsed from complete Top-20 chunk lists using **`first_occurrence_max_score`** (retaining the highest-ranked appearance of each unique `page_id`):

| Strategy | Page Hit@1 | Page Hit@5 | Page MRR@5 | Page Mean Recall@5 | Page Complete Coverage@5 | Avg Latency (Rerun) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Standalone Dense (`BGE-M3` + `sqlite-vec`)** | **65.0%** (`13/20`) | **75.0%** (`15/20`) | **0.700** | **75.0%** | **75.0%** (`15/20`) | 2,267.1 ms |
| **Standalone BM25 (`standard` tokenizer)** | 50.0% (`10/20`) | 65.0% (`13/20`) | 0.567 | 62.5% | 60.0% (`12/20`) | **2.1 ms** |
| **Standalone BM25 (`financial` tokenizer)** | 50.0% (`10/20`) | 65.0% (`13/20`) | 0.567 | 62.5% | 60.0% (`12/20`) | **1.9 ms** |
| **Hybrid RRF (`k=60`, `sqlite-vec` + `FTS5`)** | **65.0%** (`13/20`) | 65.0% (`13/20`) | 0.650 | 65.0% | 65.0% (`13/20`) | 7.8 ms* |
| **Hybrid + Reranked (`bge-reranker-v2-m3`, CPU)** | 55.0% (`11/20`) | 70.0% (`14/20`) | 0.617 | 67.5% | 65.0% (`13/20`) | 27,745.2 ms* |

*\*Cached timing disclosure: `Hybrid RRF` (`7.8 ms`) and `Hybrid + Reranked` (`27,745.2 ms`) reused the cached query vector from `Dense` (`2,267.1 ms`).*

### 3.2 Per-Category Breakdown (`Hybrid + Reranked`, All 24 Questions)

| Category | Qs | Hit@1 | Hit@5 / Recall@5 | MRR@10 | Key Observation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`digital_prose`** (`Q01–Q04`) | 4 | 75.0% | **100.0%** (`4/4`) | **0.875** | All 4 prose questions retrieved in Top 2 (`Q01, Q03, Q04` at #1; `Q02` at #2). |
| **`complex_table`** (`Q05–Q08`) | 4 | 50.0% | **75.0%** (`3/4`) | 0.583 | `Q05, Q06` at #1; reranker promoted `Q07` from `#6 → #3`; `Q08` was a rasterized slide table. |
| **`visual_chart`** (`Q09–Q13`) | 5 | **80.0%** | **100.0%** (`5/5`) | **0.900** | Slide titles & captions located all 5/5 chart pages (`Q09, Q11, Q12, Q13` at #1; `Q10` at #2). |
| **`scanned_page`** (`Q14–Q17`) | 4 | 25.0% | 25.0% (`1/4`) | 0.250 | `Q16` had an embedded text layer (#1); `Q14, Q15, Q17` had 0 digital text in `pdfplumber` (needs OCR). |
| **`calculation`** (`Q18–Q20`) | 3 | 33.3% | 33.3% (`1/3`) | 0.333 | `Q18` (Apple) at #1; `Q19` (MSCI) found at #15 (Dense had it at #2); `Q20` on scanned MDF PDF. |
| **`out_of_scope`** (`Q21–Q24`) | 4 | — | **50.0% refusal** (`2/4`) | — | Refused `Q21` (Tesla) & `Q23` (NVIDIA FY25); `Q22` (MSCI FY26) & `Q24` (El Paso FY25) passed score gate. |
| **Overall Answerable (`Q01–Q20`)** | **20** | **55.0%** | **70.0%** (`14/20`) | **0.617** | **14/15 (`93.3%`) on extractable digital pages**; 5 misses were zero-text scans/slide image. |

### 3.3 Out-of-Scope Gate & `MIN_RELEVANCE_SCORE` Calibration (`Q21–Q24` — Separate Evaluation)

- **Preserved earlier double-sigmoid baseline (`results/story2_comparison_results.json`):** In the original baseline run, an extra sigmoid was applied on top of already-sigmoided outputs, compressing `[0, 1]` into `[0.50, 0.731]`. Under that **earlier double-sigmoid implementation**, a threshold of `0.60` refused **missing-entity** queries (`Q21` Tesla, `Q23` NVIDIA FY25 → **`50.0%` OOS refusal**, `2/4`) with **`5.0%` (`1/20`)** false refusal on answerable queries (`Q15`, a zero-text scanned page).
- **Current code validation (`results/story2_reproducible_results.json`, `score_mode=raw_logit_sigmoid`):** Forcing raw-logit output via `torch.nn.Identity()` and applying a single deterministic sigmoid produced `Q21 = 0.1764` (raw `-1.5406`), `Q23 = 0.0360` (raw `-3.2883`), `Q22 = 0.9662` (raw `+3.3540`), and `Q24 = 0.9992` (raw `+7.0739`). Across `MIN_RELEVANCE_SCORE ∈ [0.20, 0.50]`, Gate 1 achieved **`2/4 (50.0%)` OOS refusal** with **`1/20 (5.0%)` answerable false refusal** (sole false refusal: zero-text `Q15`, score `0.00018`; answerable median `0.9914`). At `0.60`, false refusals rose to `2/20 (10.0%)`.
- **Why two gates are needed (structural observation):** `Q22` (MSCI FY2026 forecast) and `Q24` (El Paso FY2025) mention organizations that *exist* in the 2024 corpus, so retrieval surfaces their 2024 pages with high relevance scores. Blocking these requires **Stage-2 LLM `NOT_COVERED` prompt enforcement** *(untested proposal in this retrieval-only PoC)*.

---

## 4. Hardware, Storage & Cross-Story Comparison (`450` Pages)

> **Comparison Caveat:** Story 2 retrieval metrics below are **chunk-based** (original baseline), whereas Story 3 (`ColQwen2`) evaluates **unique pages**. Treat retrieval rows as **provisional** until Story 2's page-collapsed rerun completes.

| Metric | Story 2 (Pair B — `i5-13420H` CPU-Only) | Story 3 (Pair C — RTX 3050 4 GB GPU) | Takeaway |
| :--- | :---: | :---: | :--- |
| **Index / Parse Time (`450p`)** | `0.21s` chunk + **`18.60 min`** CPU embed + `0.31s` SQLite | `40.50s` PNG + **`16.69 min`** 4-bit GPU index | Measured CPU indexing time is comparable to Story 3's 4-bit GPU index *(GPU indexing speed for Story 2 is untested)*. |
| **Index Disk Footprint (`450p`)** | **`6.03 MB`** (`sqlite-vec` + `FTS5`) | **`83.02 MB`** (+ `142.1 MB` PNGs) | Story 2's SQLite index is **`13.8×` smaller** on disk than Story 3's patch index. |
| **Peak VRAM / RAM** | **`0.0 GB` VRAM** · **`3.15 GB` RAM** (rerank) | **`2.93 GB` VRAM** · `82.8 MB` RAM | Story 2 ran on a CPU-only laptop with `0 GB` VRAM. |
| **Avg Query Latency** | `2.26s` Dense · `3.0 ms` BM25 · `8.3 ms` Hybrid *(cached)* · **`29.42s`** Hybrid+Rerank *(cached Stage-1 + CPU rerank)* | `1.29s` ret + `18.83s` GPU VLM (`20.12s`) | `max_length=512` reduced CPU rerank vs. prior un-truncated runs (`48.4s` on old dataset); **GPU `fp16` rerank latency is an untested proposal**. |
| **Retrieval `Hit@5` (`Q01–Q20`)** | **`70.0%` Chunk Hit@5** (`93.3%` on 15 extractable digital Qs; `25%` on 4 scan Qs w/o OCR) | **`95.0%` Page Hit@5** (`100%` on scans) | **Not directly apples-to-apples** (chunk vs. page); OCR recovery is an **untested proposal**. |

---

## 5. Supplementary Finding: Financial Tokenization Edge-Case Ablation

In our earlier controlled ablation on 6 multi-company 2024 Annual Reports (`3,960` chunks, archived in `results_old_dataset/`), we explicitly audited financial tokens (`4,200`, `(1,240)`, `(4,890)`, `10-K`, `FY2024`, `non-GAAP`):

| Token | Standard Tokenizer (`[a-z0-9]+`) | Refined Financial Tokenizer | Impact on Financial Retrieval |
| :--- | :--- | :--- | :--- |
| `4,200` | `['4', '200']` | `['4200', '4', '200']` | Preserves rare-number BM25 IDF instead of matching generic `4` & `200`. |
| `(4,890)` | `['4', '890']` | `['neg_4890', '4890', '4', '890']` | Preserves accounting **loss/negative** semantics; lifted `exact_number` `Recall@5` to **`100%` (`MRR 0.87`)**. |
| `10-K` / `non-GAAP` | `['10', 'k']` / `['non', 'gaap']` | `['10-k', '10', 'k']` / `['non-gaap', ...]` | Keeps filing and accounting codes intact. |
| `FY2024` | `['fy2024']` (0 literal hits in corpus) | Keep semantic handling in `BGE-M3` | Avoided naive `"fiscal"` lexical expansion, which diluted BM25 scores on date-headed tables (`Year Ended Jan 28, 2024`). |

---

## 6. Architecture Proposals for the Backend Build *(Untested Beyond This PoC)*

1. **Untested Proposal — Pair Story 2 Retrieval with Story 1 OCR:** Integrating `Docling + Tesseract OCR` before `BGE-M3 + FTS + RRF + bge-reranker-v2-m3` is proposed to address the 4 zero-text scanned-page misses, and selective high-res VLM cropping is proposed for chart reading. Neither integration has been benchmarked in this Story 2 PoC.
2. **Keep `recursive_500t` Contextual Chunking:** Prepending `[Company | Document | Page | Type]` headers and splitting oversized tables while repeating Markdown headers kept index size to **`6.03 MB`** and achieved **`85%` overall `Co@1`** (`100%` on digital prose & charts) in the original baseline.
3. **Deployment Sizing *(GPU numbers untested)*:**
   - **Company GPU Server *(Untested Proposal)*:** Run `BGE-M3` ingestion asynchronously in the **RQ background worker** and benchmark `bge-reranker-v2-m3` on **GPU (`fp16`)** before committing to latency SLOs.
   - **CPU-Only Dev Laptops (`Tier C`):** Measured CPU reranking at `max_length=512` took `29.42s/query`; lighter rerankers (e.g., `ms-marco-MiniLM-L-6-v2`) or smaller candidate pools should be benchmarked for interactive local dev.
4. **Enforce Two-Gate Grounding *(Fresh Threshold Validation Required)*:** Re-validate `MIN_RELEVANCE_SCORE` on the current explicit single-sigmoid `pipeline/rerankers.py` implementation before setting a production cutoff, and pair it with prompt-level `NOT_COVERED` gating for wrong-year/forecast traps.
5. **Defer SQL RBAC to Backend Integration:** Apply `document_access`, `document_user_grants`, `document_group_grants`, and personal `collections` filters **inside SQL pre-filtering** for both `pgvector` and PostgreSQL FTS branches in `backend/app/retrieval/`.

---

## 7. Verifiable Artifacts

- **Cross-Story Comparison Table (Story 2 Filled):** [CAPSTONE_CROSS_STORY_COMPARISON_STORY2.md](CAPSTONE_CROSS_STORY_COMPARISON_STORY2.md)
- **Raw Shared-Corpus JSON (Original Baseline):** [results/story2_comparison_results.json](../results/story2_comparison_results.json)
- **Per-Query Shared-Corpus CSV (Original Baseline):** [results/story2_per_query.csv](../results/story2_per_query.csv)
- **Reproducible Rerun Outputs:** [results/story2_reproducible_results.json](../results/story2_reproducible_results.json), [results/story2_reproducible_per_query.csv](../results/story2_reproducible_per_query.csv), [results/story2_reproducible_rankings.csv](../results/story2_reproducible_rankings.csv)
- **Modular Pipeline & Guides:** [benchmarks/00_BENCHMARK_ARCHITECTURE.md](../benchmarks/00_BENCHMARK_ARCHITECTURE.md), [POC_EVALUATION_PLAN.md](../docs/guides/POC_EVALUATION_PLAN.md), [PIPELINE_TESTING_GUIDE.md](../docs/guides/PIPELINE_TESTING_GUIDE.md)
