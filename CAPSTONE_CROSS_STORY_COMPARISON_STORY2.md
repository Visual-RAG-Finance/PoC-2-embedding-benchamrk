# Group 24 — Capstone I Cross-Story PoC Comparison (`450`-Page Shared Corpus)

> **Shared Benchmark:** 7 Financial PDFs (`450` pages) · **24 Shared Questions** (`data/questions.json`, commit `b102fee`)  
> **Pairs:**
> - **Story 1 — Pair A (`poc-visual/`):** Taing Sothyvan, Hem Eamsocheat *(Parsing + `Qwen3` vs. Visual Crops + `Qwen2.5-VL`)*
> - **Story 2 — Pair B (`poc-retrieval/`):** Seu PuthPissoth, Yeat David *(Hybrid `BGE-M3 + BM25 + RRF + bge-reranker-v2-m3`)* — **Original Baseline Preserved (`results/story2_comparison_results.json`) + Verified Reproducible Rerun (`results/story2_reproducible_results.json`: page-collapsed metrics, verified PDF SHA-256 hashes, explicit `raw_logit_sigmoid` reranker)**
> - **Story 3 — Pair C (`poc-vision-rag/`):** Saoly Thang, Tiek Chhunhour *(Vision-First `ColQwen2` + `Qwen2.5-VL`)* — **Pre-filled (page-based metrics)**
>
> **Cross-Story Comparison Note:** Story 2 below reports both the preserved original chunk-based baseline and the verified **page-collapsed** (`first_occurrence_max_score`) rerun so Story 2 vs. Story 3 is directly comparable on unique pages. All OCR and GPU speed remarks for Story 2 remain **untested proposals**.

---

## How to Fill This Out (For Pair A & Pair B)

1. Confirm you ran against the **exact same 7 PDFs (`450` pages)** and **24 questions (`Q01–Q24`)** from `data/questions.json`.
2. Fill in your `[TBD]` cells in Tables 1–3 and add 2–3 key takeaways in Section 4.
3. Send the updated Markdown back so we can merge it into the final Capstone I slide deck and `vision-first-findings.md`.

---

## 1. Overall Cross-Story Scorecard

| Dimension | Story 1 *(Pair A — Visual Reading)* | Story 2 *(Pair B — Hybrid Retrieval)* | Story 3 *(Pair C — Vision-First `ColQwen2`)* |
| :--- | :---: | :---: | :--- |
| **Core Stack** | `PyMuPDF + Docling + Tesseract + Qwen3` vs. `Crops + Qwen2.5-VL` | `pdfplumber + recursive_500t + BGE-M3 + sqlite-vec/FTS5 + RRF + bge-reranker-v2-m3 (max_len=512)` | `ColQwen2` (4-bit NF4) + `Qwen2.5-VL:3b` (`768 px`) |
| **Retrieval Hit@1** | *N/A or TBD* | **`55.0%` Page & Chunk** (`11/20`) Hybrid+Rerank · **`65.0%` Page & Chunk** (`13/20`) Dense / Hybrid RRF | **`90.0%` Page** (`18/20`) |
| **Retrieval Hit@5 / Recall@5** | *N/A or TBD* | **`70.0%` Page Hit@5** (`67.5%` Mean Recall@5, `65.0%` Complete Cov@5) Hybrid+Rerank · **`75.0%` Page Hit@5 / Mean Recall@5 / Cov@5** (`15/20`) Dense *(5 misses on zero-text scans/slide image)* | **`95.0%` Page** (`19/20`) |
| **Retrieval MRR** | *N/A or TBD* | **`0.617` Page MRR@5** Hybrid+Rerank · **`0.700`** Dense · **`0.650`** Hybrid RRF *(Chunk MRR@10: `0.617` / `0.700` / `0.665`)* | **`0.925` Page** |
| **QA Accuracy (20 Answerable)** | *[TBD — Text vs. Crop VLM]* | *N/A (Retrieval-only Story 2 PoC)* | **`30.0%` strict** (`6/20`) · `50.0%` w/ partial (`+4` partial) |
| **Out-of-Scope Refusal (`Q21–Q24`)** | *[TBD]* | **`50.0%` validated (`raw_logit_sigmoid`, `τ ∈ [0.20, 0.50]`)** (`2/4` refused: `Q21` `0.176`, `Q23` `0.036`; `1/20 = 5.0%` false refusal on zero-text `Q15`; `Q22` `0.966` & `Q24` `0.999` need LLM `NOT_COVERED` gate) | **`75.0%`** (`3/4` `NOT_COVERED`; `Q24` year trap) |
| **Peak VRAM / RAM** | *[TBD]* | **`0.0 GB` VRAM** (CPU-only) · **`3.07–3.15 GB` RAM** (rerank) · `0.21 GB` Python index RAM *(Ollama daemon RAM not measured in Python RSS)* | **`2.93 GB` VRAM** (4-bit GPU) · `82.8 MB` index RAM |
| **Index / Parse Time (`450p`)** | *[TBD]* | `0.32s` chunk + **`19.74 min`** (`1,184.6s` rerun; `18.60 min` baseline CPU Ollama `bge-m3`, `884` chunks) + `0.35s` SQLite index | **`16.69 min`** (4-bit GPU) · `40.50s` PNG render |
| **Index Disk Size (`450p`)** | *[TBD]* | **`6.03 MB`** (`sqlite-vec` + `FTS5` `.db`, **`13.8×` smaller** than Story 3) | **`83.02 MB`** (`339,142` patch vectors) |
| **Avg Query Latency** | *[TBD]* | **`27.75s` rerun / `29.42s` baseline** Hybrid+Rerank *(cached Stage-1 query vector + CPU `max_len=512` rerank)* · **`2.27s`** Dense CPU *(uncached)* · **`7.8 ms`** Hybrid RRF *(cached)* · **`1.9–2.1 ms`** BM25 | **`20.12s/query`** (`1.29s` ret + `18.83s` GPU VLM) |
| **Role in Final System** | *[TBD]* | **Proposed core text/table retrieval backbone** *(untested proposals: pair with Story 1 OCR for scans & benchmark GPU `fp16` reranker)* | **Defer full-page VLM to Phase 2; use selective crop/scan routing** |

---

## 2. Per-Category Accuracy Comparison (`24` Shared Questions)

| Category | Qs | Story 1 — Text (`Qwen3`) | Story 1 — Visual Crop (`Qwen2.5-VL`) | Story 2 — Hybrid+Rerank (`Recall@5 / MRR`) | Story 3 — Retrieval (`Hit@1 / Hit@5`) | Story 3 — VLM QA (`Strict`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`digital_prose`** (`Q01–Q04`) | 4 | *[TBD]* | *[TBD]* | **100.0% / `0.875`** (`Hit@1: 75.0%`) | **100% / 100%** (`1.000`) | **75.0%** (`3/4`, `1` partial) |
| **`complex_table`** (`Q05–Q08`) | 4 | *[TBD]* | *[TBD]* | **75.0% / `0.583`** (`Hit@1: 50.0%`; `Q08` slide image) | **100% / 100%** (`1.000`) | **25.0%** (`1/4`, `3` false refusal) |
| **`visual_chart`** (`Q09–Q13`) | 5 | *[TBD]* | *[TBD]* | **100.0% / `0.900`** (`Hit@1: 80.0%` — 5/5 slides!) | **100% / 100%** (`1.000`) | **20.0%** (`1/5`, `2` partial) |
| **`scanned_page`** (`Q14–Q17`) | 4 | *[TBD]* | *[TBD]* | **25.0% / `0.250`** (`1/4`; `pdfplumber` has no OCR) | **75.0% / 100%** (`0.875`) | **25.0%** (`1/4`, `1` partial) |
| **`calculation`** (`Q18–Q20`) | 3 | *[TBD]* | *[TBD]* | **33.3% / `0.333`** (`1/3`; `Q20` scanned, `Q19` #15) | **66.7% / 66.7%** (`0.667`) | **0.0%** (`0/3`) |
| **`out_of_scope`** (`Q21–Q24`) | 4 | *[TBD]* | *[TBD]* | **50.0% refusal** (`2/4` via score gate; `5.0%` false refusal) | — | **75.0% refusal** (`3/4`) |
| **Overall** | **24** | *[TBD]* | *[TBD]* | **70.0% / `0.617`** (`Hit@1: 55.0%`, `Hit@20: 75.0%`) | **90.0% / 95.0% (`0.925`)** | **30.0% ans. (`6/20`) · 37.5% total (`9/24`)** |

---

## 3. Hardware, Storage & Latency Comparison (`450` Pages)

| Track & Hardware Tier | Precision / Setup | Prep / Index Time (`450p`) | Peak VRAM / RAM | Disk Footprint | Avg Query Latency | Fits 4 GB Laptop? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Story 1 (Pair A)** — *[Hardware]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **Story 2 (Pair B)** — `i5-13420H` · `16 GB` RAM (CPU-only) | `BGE-M3` (Ollama CPU) + `sqlite-vec`/`FTS5` + `bge-reranker-v2-m3` (`fp32`, `max_len=512`) | `0.21s` chunk + **`18.60 min`** embed (`0.79 ch/s`) + `0.31s` index | **`0.0 GB` VRAM** · **`3.15 GB` RAM** (rerank) | **`6.03 MB`** (`sqlite-vec` + `FTS5`) | **`29.42s`** Hybrid+Rerank *(cached Stage-1)* · `2.26s` dense *(uncached)* · `8.3 ms` Hybrid *(cached)* · `3.0 ms` BM25 | **Yes** (CPU RAM only; GPU `fp16` rerank latency is an **untested proposal**) |
| **Story 3 (Pair C)** — RTX 3050 4 GB | `ColQwen2` **4-bit NF4** + `qwen2.5vl:3b` (`768 px`) | `40.50s` render + **`16.69 min`** index | **`2.93 GB` VRAM** | `142.1 MB` PNG + **`83.02 MB`** idx | **`20.12s`** (`1.29s` ret + `18.83s` VLM) | **Yes** (`0` OOM, `~1.17 GiB` free) |
| **Story 3 (Pair C)** — RTX 3050 4 GB | `ColQwen2` **FP16** *(20p probe)* | `~2.44 hrs` projected (`8.76×` slower) | **`4.97 GB` VRAM** *(spill / OOM)* | `~83 MB` idx | — | **No** (exceeds 4 GB at load) |
| **Story 3 (Pair C)** — CPU-only | `ColQwen2` **BF16** *(4p probe)* + CPU VLM | `~17.24 hrs` projected (`62.0×` slower) | CPU RAM | `~83 MB` idx | `67.7–86.5s` VLM (1 img) | N/A (too slow) |

---

## 4. Key Failure Modes & Architecture Takeaway (Per Pair)

### Story 1 — Pair A (`poc-visual/`)
- **Where `Docling + Tesseract + Qwen3` succeeded / failed:** *[TBD]*
- **Where `Visual Crops + Qwen2.5-VL` helped:** *[TBD]*
- **Recommended routing rule:** *[TBD]*

### Story 2 — Pair B (`poc-retrieval/`)
- **Dense vs. BM25 vs. Hybrid+Reranker impact:**
  - On digital pages in the original **chunk-based** baseline, text+table retrieval reached **`100%` Chunk Hit@5 on `digital_prose` (`4/4`)**, **`100%` Chunk Hit@5 on `visual_chart` (`5/5` slides located via titles/captions)**, and **`75%` on `complex_table` (`3/4`)**—using only **`6.03 MB`** of disk (`13.8×` smaller than Story 3's `83.02 MB` visual index).
  - Overall **Chunk `Hit@5`** (`70.0%` Hybrid+Rerank, `75.0%` Dense) was capped at `75.0%` (`15/20`) because `pdfplumber` has **no OCR**—missing `Q14, Q15, Q17, Q20` on zero-text scanned PDFs (`MDF` & `Rwanda PFM`) and `Q08` on a rasterized table slide. *(Untested proposal: pairing Story 2 retrieval with Story 1's Docling + Tesseract OCR is hypothesized to address scanned pages, pending empirical verification.)*
  - Across strategies, `Dense` (`Chunk Hit@5 = 75.0%`, `Chunk MRR@10 = 0.700`) outperformed standalone `BM25` (`65.0%`, `MRR = 0.574`, `2.4–3.0 ms`) on multi-sentence natural questions, while `bge-reranker-v2-m3` (`max_length=512`) lifted `Hybrid RRF` `Chunk Hit@5` from `65.0% → 70.0%` (e.g., promoting `Q07` from `#6 → #3`) at `29.42s/query` on CPU *(cached Stage-1 query vector; GPU `fp16` latency is an untested proposal)*.
- **Out-of-Scope `MIN_RELEVANCE_SCORE` threshold *(Earlier Double-Sigmoid Baseline — Fresh Validation Required)*:**
  - **Preserved baseline observation:** In the earlier double-sigmoid run, threshold `0.60` refused `2/4 = 50%` of OOS queries (`Q21` Tesla, `Q23` NVIDIA FY25) with `1/20 = 5%` false refusal (zero-text `Q15`). Because `pipeline/rerankers.py` now uses explicit single-sigmoid conversion from raw logits, **no threshold is validated on current code yet**.
  - **Same-entity temporal/forecast traps** (`Q22` MSCI FY2026 forecast, `Q24` El Paso FY2025) scored high under retrieval because those organizations exist in the 2024 corpus—motivating **Stage-2 LLM `NOT_COVERED` prompt gating** *(untested proposal in this retrieval-only PoC)*.
- **Financial punctuation / table token findings:**
  - Standard alphanumeric tokenization (`[a-z0-9]+`) breaks comma-separated numbers (`4,200 → ['4', '200']`), strips accounting negative parentheses (`(4,890) → ['4', '890']`), and splits `10-K → ['10', 'k']`; our prior multi-company ablation proved financial tokenization (`4200`, `neg_4890`, `10-k`) raised `exact_number` `Recall@5` to `100%` (`MRR 0.87`), while naive `FY2024 → fiscal` expansion caused score dilution on date-headed tables.
  - Prepending `[Company | Document | Page | Type]` headers and capping oversized tables (`recursive_500t`, `884` chunks) achieved **`85.0%` `Co@1`** (including `100%` across all digital categories) and kept index size to **`6.03 MB`**.

### Story 3 — Pair C (`poc-vision-rag/`) *(Pre-filled)*
- **`ColQwen2` 4-bit retrieval is strong (`95.0%` Hit@3/5, `MRR 0.925`):** Placed the exact target page in Top-3 for `19/20` answerable questions (including `4/4` on zero-text & image-heavy scans) while fitting inside `2.93 GB` VRAM.
- **`qwen2.5vl:3b` @ `768 px` full-page reading is the bottleneck (`30.0%` strict QA):** Shrinking full pages to `768 px` to avoid 4 GB VRAM OOM blurred dense tables and scans, causing `7` false `NOT_COVERED` refusals and `6` chart/column/math errors (`13/14` total failures).
- **Verdict (`SCRUM-209`):** **Defer full end-to-end Vision-First RAG to Phase 2.** Use Story 1 + Story 2 as the core text/table pipeline and route only visual charts and zero-text scanned pages as **high-resolution cropped regions** (not `768 px` full pages) to `Qwen2.5-VL`.
