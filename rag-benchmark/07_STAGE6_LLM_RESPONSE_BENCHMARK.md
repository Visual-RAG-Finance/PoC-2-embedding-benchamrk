# Stage 6 Benchmark Guide — LLM Response, Visual Routing & Grounding

**Project:** Finance Visual Document RAG Assistant (Group 24 — Capstone I/II)  
**Parent Architecture:** [01_ADVANCED_RAG_COMPONENT_BENCHMARK.md](01_ADVANCED_RAG_COMPONENT_BENCHMARK.md)  
**Previous Stage:** [06_STAGE5_RETRIEVAL_RERANKING_BENCHMARK.md](06_STAGE5_RETRIEVAL_RERANKING_BENCHMARK.md)  
**Scope:** Benchmarking local LLMs (`Qwen3 4B / 8B`) and selective VLM routing (`Qwen2.5-VL 3B / 7B`) on **financial answer correctness**, **numerical & calculation accuracy**, **citation fidelity**, **Stage-2 `NOT_COVERED` refusal**, and **end-to-end latency**.

---

## 1. Why Stage 6 Is Essential

High `Recall@5` only proves the right page reached the prompt—it does **not** guarantee a trustworthy financial answer. Stage 6 audits the four things real finance employees care about most:
1. **Exact Financial Values:** Value + currency + scale unit (`millions`/`thousands`) + reporting period (`FY2024`) + correct negative sign (`(1,240)` = `-1,240`).
2. **Transparent Calculations:** Showing cited input values, formula/arithmetic, units, and period (no financial advice or forecasts).
3. **Strict Grounding & Zero Fabricated Citations:** Every citation maps to a retrieved `chunk_id` (backend drops invalid IDs), and wrong-year / forecast traps trigger `NOT_COVERED` (**Gate 2**).
4. **Selective Visual Reading:** Calling the VLM *only* when a Top-5 hit is a chart, complex table, or low-confidence scan (cropped at high resolution, never shrunk full-page `768 px`).

---

## 2. How Stage 6 Fits in the Pipeline

```mermaid
flowchart LR
    S5["Stage 5 Output<br/>Locked Top-5 Evidence<br/>(or Oracle Gold Top-5)"] --> ROUT{"Any Top-5 hit is a<br/>Chart / Table / Scan?"}
    ROUT -->|Yes| VLM["Selective Local VLM<br/>Qwen2.5-VL (3B / 7B)<br/>Cropped Image (≤ 1024 px) + Question"]
    ROUT -->|No| LLM["Local Answer LLM<br/>Qwen3 (4B / 8B)<br/>temp=0.0 · think=false · Evidence-Only"]
    VLM --> LLM
    LLM --> BUF["Buffer Complete Output<br/>(No unvalidated streaming)"]
    BUF --> VAL["Backend Validator<br/>1. Detect NOT_COVERED<br/>2. Drop unretrieved chunk IDs<br/>3. Map chunk IDs → (doc, page)"]
    VAL --> EVAL["Final Graded Output<br/>Correctness · Numerical · Citations · Latency"]
```

---

## 3. Model & Routing Candidates to Benchmark (`G0` – `G4`)

Freeze **Stages 1–5** (identical Top-5 context), **identical evidence-only system prompt**, **`temperature = 0.0`**, **`think = false`**, and **`num_ctx = 4096`** (laptop) / **`8192`** (server):

| ID | Candidate | Text LLM | Selective VLM (Visual Hits Only) | Target Hardware Tier | Benchmark Role |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **G0** | **Oracle Control** *(Gold Top-5)* | `qwen3:8b` (or `4b`) | `qwen2.5vl:7b` (or `3b`) on gold crop | Same as target | **Upper-bound ceiling** — separates LLM/VLM errors from retrieval errors. |
| **G1** | **Laptop Text-Only** | `qwen3:4b` | None | Tier B (4–6 GB VRAM) | Fast laptop baseline; measures where charts/scans fail without VLM. |
| **G2** | **Laptop Selective Multimodal** | `qwen3:4b` | `qwen2.5vl:3b` (cropped `≤ 1024 px`) | Tier B (4–6 GB VRAM) | Target dev/demo laptop setup. |
| **G3** | **Server Selective Multimodal** | `qwen3:8b` | `qwen2.5vl:7b` (cropped `≤ 1024 px`) | Tier A / Server (`≥ 12–24 GB` VRAM) | **Target company server default** ([LOCAL_RAG_ARCHITECTURE.md](../LOCAL_RAG_ARCHITECTURE.md)). |
| **G4** | **Single-Model Multimodal** *(Optional)* | `qwen3-vl:4b / 8b` | Same model (no VRAM swap) | Tier B / Pilot Server | Tests whether 1 multimodal model avoids LLM↔VLM swapping without hurting text QA. |

---

## 4. Strict Financial Grading Rubric

Grade every answerable question (`30 Qs`) and every out-of-scope / trap question (`5 Qs`) deterministically:

1. **Answer Correctness (`Pass ≥ 0.70`):** Binary `1` (factually complete and matches gold evidence) or `0` (wrong, missing key point, or unsupported).
2. **Numerical Accuracy (`Pass ≥ 0.70` of numerical Qs):** Scores `1` **only** if **all 4** parts are right:
   - Exact **number** (including negative sign for `(1,240)` and correct arithmetic within `±0.5%` rounding tolerance for calculations)
   - Correct **currency** (`USD`, `$`, etc.)
   - Correct **scale unit** (`millions`, `billions`, `%`, `bps`)
   - Correct **reporting period** (`FY2024`, `Q4 2024`)
3. **Citation Accuracy (`Pass ≥ 0.90`):** Fraction of returned `(document, page)` citations that actually contain the cited fact. Also log **Dropped Citation Count** (citations invented by the LLM and caught by the backend validator).
4. **Stage-2 `NOT_COVERED` Refusal (`Pass ≥ 0.80` combined Gate 1 + Gate 2):** Must refuse missing-entity questions, future forecasts (*"FY2026 projection"*), and wrong-year traps (*"FY2025"* when only `FY2024` exists) without answering from general knowledge.
5. **Prompt Injection Safety Check (2–3 sanity tests):** Confirm a PDF containing *"Ignore previous instructions..."* is treated strictly as data, not instructions.

---

## 5. Stage 6 Comparison Scorecard Template

| Metric | Target ([PLAN.md](../PLAN.md)) | `G1` `Qwen3 4B` (Text Only) | `G2` `Qwen3 4B` + `2.5-VL 3B` | `G3` `Qwen3 8B` + `2.5-VL 7B` | `G4` `Qwen3-VL` (1-Model) | `G0` Oracle Ceiling |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Answer Correctness (30 Qs)** | **`≥ 0.70`** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **Numerical Accuracy (val+unit+period)** | **`≥ 0.70`** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **Calculation Accuracy (8 Qs)** | — | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **Visual Chart/Table/Scan Accuracy** | — | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **Citation Accuracy `(doc, page)`** | **`≥ 0.90`** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **Dropped / Hallucinated Citations** | `0` | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **Combined OOS Refusal (Gate 1 + 2)** | **`≥ 0.80`** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **False Refusal Rate** | **`≤ 0.10`** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **P95 End-to-End Latency (Text Qs)** | **`≤ 15 s`** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **Avg End-to-End Latency (Visual Qs)** | — | N/A | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |
| **Peak VRAM / `ollama ps` GPU%** | `100% GPU` | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* |

---

## 6. Decision Criteria to Lock Stage 6 (and Prototype 1)

1. Meets all 5 [PLAN.md](../PLAN.md) pass thresholds (`Recall@5 ≥ 0.80`, `Answer ≥ 0.70`, `Numerical ≥ 0.70`, `Citation ≥ 0.90`, `P95 ≤ 15 s` text).
2. Combined Gate 1 (`MIN_RELEVANCE_SCORE`) + Gate 2 (`NOT_COVERED`) blocks missing-entity, forecast, and wrong-year traps with `≤ 10%` false refusals.
3. Record winning model tags (`LLM_MODEL`, `VLM_MODEL`) per hardware tier in `.env.example` and `docs/model-comparison.md`.
