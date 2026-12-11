# Chapter 3 — Chunking Strategies & Contextual Metadata

## 1. Why Naive Fixed-Size Chunking Fails on Financial Reports
In our early baseline (`fixed_v1`: 1,000-char sliding window, no headers, raw whole tables), we saw three clear failures:
1. **Cross-company collisions:** Every annual report has a page titled *"Consolidated Statements of Income"*. Without the company name inside the chunk, embeddings confused NVIDIA, Alphabet, Apple, and Microsoft tables.
2. **Broken tables:** Splitting a table mid-row detached numbers from their row labels, years (`FY2024`), and units (`in millions`).
3. **Bloated index:** `fixed_v1` generated `3,960` chunks on 6 annual reports, nearly doubling embedding time compared to structured chunking (`2,161` chunks).

## 2. What Actually Worked: `recursive_500t` + Two Financial Safeguards
Upgrading to `recursive_500t` (~500 tokens, 15% overlap) with two domain-specific rules produced an immediate jump on the exact same embeddings (`ollama_bge_m3`):
- **`R@1` jumped from `0.45 → 0.65` (`+20%`)**
- **`R@5` jumped from `0.70 → 0.80` (`+10%`)**
- **`MRR@10` jumped from `0.58 → 0.72` (`+0.14`)**
- **`Co@1` (correct company at #1) rose to `95%`** (and `100%` on digital prose/charts in the shared 450-page benchmark)

The two safeguards that drove this lift:
1. **Contextual Header Injection:** Prepending `[Company: X | Document: Y | Page: N | Type: table]` to every chunk.
2. **Header-Repeating Markdown Table Splits:** Never splitting inside a row, and repeating the table header + separator row whenever a table exceeds `2,400` characters.

## 3. Comparing All 5 Chunking Families (and Why We Rejected LLM Chunking)
- **Fixed-size:** Fast baseline only; ignores structure.
- **Recursive (`recursive_500t`):** Best practical balance of accuracy, speed, and bounded chunk length.
- **Document-based (Docling Sections / `HybridChunker`):** Ideal upgrade once Docling partitioning is active (`Item 7`, `Note 12`).
- **Semantic (sentence cosine drop):** Extra CPU embedding cost at ingest time; must be benchmarked against `recursive_500t` to verify if it actually helps structured finance text.
- **LLM-based (Proposition Chunking):** **Rejected for local financial RAG** — running a local LLM on every page takes hours per upload, risks mutating exact financial figures, and breaks strict `(page, bbox)` provenance.

## 4. Key Takeaways to Remember
1. **Chunking is one of the highest-ROI levers in RAG** — often bigger than swapping embedding models.
2. **Always keep max chunk size bounded (~500–600 tokens)** so downstream cross-encoder rerankers (`max_length=512`) don't truncate key figures at the bottom of a chunk.
3. **Never let a chunk lose its company, page, table header, or unit.**
