# Stage 1 Benchmark Guide — Financial PDF Data Pre-Processing

**Project:** Finance Visual Document RAG Assistant (Group 24 — Capstone I/II)  
**Parent Architecture:** [01_ADVANCED_RAG_COMPONENT_BENCHMARK.md](01_ADVANCED_RAG_COMPONENT_BENCHMARK.md)  
**Scope:** Designing and benchmarking a clean, efficient **Data Pre-Processing** stage (*Extraction + Cleaning + Transformation*) on real financial PDFs to optimize both **indexing efficiency** and **downstream RAG accuracy**.

---

## 1. Why Optimize Data Pre-Processing First?

In Advanced RAG, **garbage in = slow, noisy indexing + broken retrieval**:
1. **Indexing Efficiency:** Stripping repeated headers/footers, duplicate table text, and junk boxes reduces total characters and chunk count—directly cutting `BGE-M3` embedding time and PostgreSQL index size.
2. **Financial Fidelity:** Our Story 2 benchmark proved that `pdfplumber` without OCR capped retrieval at `75%` (`25%` on scanned pages) and did not deduplicate table text from raw page text.
3. **Downstream Readiness:** Partitioning pages into typed elements (`heading`, `paragraph`, `table`, `figure`) with bounding boxes (`bbox`) feeds both `recursive_500t` chunking and selective VLM figure cropping.

---

## 2. Target Stage 1 Architecture (Extraction → Cleaning → Transformation)

```mermaid
flowchart LR
    RAW["Raw Financial PDF"] --> TRIAGE["1. Fast Page Triage (PyMuPDF)<br/>Count pages · Check text layer"]
    TRIAGE -->|"Digital page"| DOC["2a. Layout Parsing (Docling)<br/>Reading order · Tables · Figures"]
    TRIAGE -->|"Scanned page<br/>(low/zero text)"| OCR["2b. Selective OCR<br/>Docling + Tesseract (eng)"]
    OCR --> CLEAN["3. Financial Data Cleaning<br/>Strip headers/footers · Deduplicate tables<br/>Fix hyphen wraps · Drop junk boxes"]
    DOC --> CLEAN
    CLEAN --> TRANS["4. Data Transformation<br/>Standardized JSON Schema<br/>(headings · paragraphs · tables · figures + bbox)"]
    TRANS --> NEXT["Ready for Stage 2:<br/>Chunking (recursive_500t)"]
```

---

## 3. Financial Data Cleaning Checklist

### What to Remove / Normalize (Noise Reduction)
- [ ] **Repeating running headers & footers:** Lines appearing in the top/bottom margin of `> 50%` of pages (e.g., `"Apple Inc. | 2024 Form 10-K | 42"`).
- [ ] **Standalone page numbers & watermarks:** Isolated numbers at page edges (`- 14 -`, `CONFIDENTIAL`, `DRAFT`).
- [ ] **Table-in-prose duplication:** Ensure text inside a table's bounding box is stored **only** in the clean Markdown `table` element—never duplicated as scrambled lines inside `paragraph` text.
- [ ] **Broken line-wrap hyphens:** Rejoin words split across PDF line breaks (`oper-\nating` → `operating`), while preserving true hyphenated financial codes (`10-K`, `non-GAAP`, `year-over-year`).
- [ ] **Excess whitespace & empty cells:** Collapse repeated spaces/tabs, normalize `\r\n → \n`, replace `None` table cells with `""`.
- [ ] **Junk tables:** Drop empty or decorative boxes (`< 60` chars or `< 2` data rows).

### Financial Safety Rules (NEVER Strip These)
- **Thousand separators:** Keep `4,200` intact (do not split or delete digits).
- **Accounting negatives in parentheses:** Keep `(1,240)` intact—parentheses denote a **negative** financial value (`-1,240`).
- **Currency, percent & scale units:** Keep `$`, `€`, `USD`, `%`, `bps`, `(in millions)`, `(in thousands)` attached to tables and figures.
- **Filing & period codes:** Keep `10-K`, `20-F`, `Item 7`, `Note 12`, `FY2024`, `Q4 2024` unmodified.

---

## 4. Standardized Transformed Output Schema (Pre-Chunking)

Every pre-processing candidate must output the **exact same JSON schema** so Stage 2 (`Chunking`) stays 100% swappable:

```json
{
  "document": "CompanyX_FY2024_10K.pdf",
  "company": "CompanyX",
  "parser_variant": "P3_docling_selective_ocr",
  "total_pages": 120,
  "pages": [
    {
      "page": 42,
      "is_scanned": false,
      "ocr_confidence": null,
      "elements": [
        {
          "element_id": "p42_e1",
          "type": "heading",
          "section_title": "Item 7. Management's Discussion and Analysis",
          "content": "Consolidated Statements of Operations",
          "bbox": [72.0, 54.0, 520.0, 74.0]
        },
        {
          "element_id": "p42_e2",
          "type": "table",
          "section_title": "Consolidated Statements of Operations",
          "content": "| Metric ($ in millions) | FY2024 | FY2023 |\n| --- | --- | --- |\n| Total Revenue | 4,200 | 3,850 |\n| Net Income (Loss) | (1,240) | 410 |",
          "bbox": [72.0, 90.0, 540.0, 310.0]
        },
        {
          "element_id": "p42_e3",
          "type": "figure",
          "section_title": "Consolidated Statements of Operations",
          "content": "[Figure crop saved at storage/crops/doc_p42_f1.png]",
          "image_path": "storage/crops/doc_p42_f1.png",
          "bbox": [72.0, 340.0, 540.0, 580.0]
        }
      ]
    }
  ]
}
```

---

## 5. Controlled Benchmark Variants (`P0` – `P3`)

Freeze the **raw PDFs**, **Stage 2 Chunker (`recursive_500t`)**, **Stage 3 Embedder (`st_bge_small` for fast iteration / `BGE-M3` for final confirmation)**, and **Stage 5 Retriever (`hybrid_rrf`)**. Swap **only** Stage 1:

| Variant | Pipeline | What This Isolates |
| :---: | :--- | :--- |
| **P0** | **Raw `pdfplumber`** *(current `src/ingestion.py`)* | Baseline: no header/footer cleaning, no table-from-text deduplication, no OCR. |
| **P1** | **Cleaned `pdfplumber`** | Pure **Data Cleaning** impact: adds header/footer removal, table-in-prose deduplication, hyphen repair, and junk-table filtering. |
| **P2** | **`Docling` (Digital Only)** | Pure **Layout & Transformation** impact: multi-column reading order, structural partitioning, clean table extraction (no OCR). |
| **P3** | **`PyMuPDF` Triage + `Docling` + Selective `Tesseract OCR`** | **Full Target Production Pipeline:** adds selective OCR only on scanned pages while keeping digital pages fast. |

---

## 6. Metrics & How to Measure Them

### A. Indexing Efficiency & Noise Reduction
1. **Parse Time (`sec/page` and total min):** Wall-clock time across all PDFs (measured separately for digital vs. scanned pages).
2. **Peak CPU RAM (GB):** Measured via OS process profiling (`psutil`).
3. **Character Reduction (% vs. `P0`):** How much boilerplate/duplicate noise was removed without losing real content.
4. **Total Chunks Produced:** Fewer noisy chunks directly lowers `BGE-M3` embedding time and DB index size.

### B. Financial Data Fidelity
5. **Gold-Number Survival Rate (%):** Check a fixed list of 20–30 exact financial figures from the PDFs (including `4,200`, `(1,240)`, percentages, and table units) — what % appear intact in the transformed JSON?
6. **Table Structure Accuracy (%):** Spot-check 5–10 dense financial tables for intact row labels, aligned year columns, and preserved unit headers (`in millions`).
7. **Scanned-Page Recovery (%):** % of scanned pages that produce readable text (`> 100` valid characters) vs. `0` characters in `P0`.

### C. Downstream Retrieval Impact (Proof That Cleaning Helps RAG)
8. **Downstream `Recall@5` & `MRR@10`:** Run the frozen downstream pipeline (`recursive_500t` → embedder → `hybrid_rrf`) on `P0`, `P1`, `P2`, and `P3` and compare overall + per-category (`digital_prose`, `complex_table`, `scanned_page`).

---

## 7. Stage 1 Comparison Scorecard Template

### 7.1 Overall Variant Scorecard
| Metric | `P0` Raw `pdfplumber` | `P1` Cleaned `pdfplumber` | `P2` `Docling` (Digital) | `P3` `Docling` + Selective OCR | Target / Winner |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Total Parse Time (min)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Fast enough for RQ worker |
| **Avg Time / Digital Page (s)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Minimize |
| **Avg Time / Scanned Page (s)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | OCR only on scans |
| **Peak RAM (GB)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Fits laptop & worker |
| **Noise Removed (% chars vs. P0)** | `0%` | *[TBD]* | *[TBD]* | *[TBD]* | Higher signal-to-noise |
| **Total Chunks (`recursive_500t`)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Fewer duplicate chunks |
| **Gold-Number Survival (%)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | **`≥ 95%`** |
| **Scanned-Page Recovery (%)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | **`100%`** |
| **Downstream `Recall@5` (Overall)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | **`≥ 0.80`** |
| **Downstream `Recall@5` (Scans)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Closes Story 2 gap |
| **Downstream `MRR@10`** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Highest |

### 7.2 Failure Spot-Check Log (Record Any Broken Pages Here)
| Document | Page | Page Type (`digital` / `table` / `scan`) | Variant | Issue Observed (e.g., dropped negative sign, merged columns, missed scan) | Fix Needed |
| :--- | :---: | :---: | :---: | :--- | :--- |
| *[TBD]* | — | — | — | — | — |
