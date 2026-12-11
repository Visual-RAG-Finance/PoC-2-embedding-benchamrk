# Chapter 2 — Financial PDF Pre-Processing, Selective OCR & Data Cleaning

## 1. The Hard Lesson From Story 2: No OCR = Hard Accuracy Ceiling
In our 450-page shared benchmark ([STORY2_FINAL_BENCHMARK_REPORT.md](../../poc-embedding-models/STORY2_FINAL_BENCHMARK_REPORT.md)), our retrieval stack scored **`93.3%` Hit@5** on extractable digital pages—yet overall `Hit@5` dropped to **`70.0%–75.0%`**.

**Why?** Because `pdfplumber` only reads embedded digital text layers. Every zero-text scanned PDF (`MDF`, `Rwanda PFM`) and rasterized table slide (`Q08`) returned `0` characters.
- **Lesson:** Retrieval can never find text that ingestion failed to extract. **OCR must happen at ingestion time**, before chunking and embedding.

## 2. Selective OCR Saves Huge Compute
Running OCR on all 450 pages of a financial corpus is slow and unnecessary when 80%+ of pages are already digital.
- **Solution:** Use **PyMuPDF** first as a millisecond text-layer check per page (`is_scanned`).
- Route **digital pages** directly through **Docling** (fast layout + table extraction), and invoke **Tesseract OCR** *only* on pages with little or no text layer.

## 3. Data Cleaning vs. Data Transformation (Advanced RAG Indexing)
Good pre-processing has two distinct jobs before chunking:
1. **Data Cleaning (Noise Reduction):**
   - Strip repeating running headers/footers (`"Form 10-K | Page 42"`), watermarks, and junk tables (`< 60` chars or `< 2` data rows).
   - **Deduplicate tables from body text:** `pdfplumber`'s `extract_text()` also reads table cells, causing numbers to be indexed twice (once messy, once clean).
   - Rejoin broken PDF line-wrap hyphens (`oper-\nating` → `operating`).
2. **Data Transformation (Standardized Schema):**
   - Partition each page into logical elements (`heading`, `paragraph`, `table`, `figure`) with `(document, page, section_title, bbox, is_scanned)`.

## 4. Financial Safety Rules (What NEVER to Clean Away)
Generic text cleaners can silently destroy financial meaning:
- **Never strip commas** in `4,200` carelessly without preserving the number.
- **Never strip parentheses** around `(1,240)` — in accounting, parentheses mean a **negative number (`-1,240`)**!
- **Never drop currency, `%`, or scale headers** (`$ in millions`, `in thousands`).

## 5. Key Takeaways to Remember
1. **Garbage in = slow, noisy indexing + broken retrieval.** Cleaner text creates fewer, higher-signal chunks.
2. **Always triage digital vs. scanned pages first** so OCR runs only where needed.
3. **Preserve accounting notation (`(1,240)`, units, periods) at all costs.**
