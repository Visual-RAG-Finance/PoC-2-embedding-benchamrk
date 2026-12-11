# Stage 2 Benchmark Guide — Financial PDF Chunking Strategies

**Project:** Finance Visual Document RAG Assistant (Group 24 — Capstone I/II)  
**Parent Architecture:** [01_ADVANCED_RAG_COMPONENT_BENCHMARK.md](01_ADVANCED_RAG_COMPONENT_BENCHMARK.md)  
**Previous Stage:** [02_STAGE1_PREPROCESSING_BENCHMARK.md](02_STAGE1_PREPROCESSING_BENCHMARK.md)  
**Scope:** Benchmarking chunking strategies on cleaned, structured financial PDFs to balance **context preservation**, **table/number integrity**, **retrieval accuracy**, and **embedding/reranking speed**.

---

## 1. Why Chunking Is Critical for Financial PDFs

Generic text splitters break financial reports in three predictable ways:
1. **Orphaned Numbers:** Splitting a Balance Sheet or Income Statement mid-table detaches figures (`4,200`, `(1,240)`) from their row labels, year columns (`FY2024`), and unit headers (`$ in millions`).
2. **Cross-Company Confusion:** Without document metadata in each chunk, identical section titles (*"Consolidated Statements of Operations"*) across multiple companies collide in vector space.
3. **Downstream Speed Penalty:** Too many tiny chunks slow down `BGE-M3` bulk indexing; oversized chunks (`> 2,500` chars) slow down `bge-reranker-v2-m3` cross-encoder scoring ($O(n^2)$ attention).

---

## 2. How Stage 2 Fits in the Indexing Pipeline

```mermaid
flowchart LR
    S1["Stage 1 Output<br/>Standardized Clean JSON<br/>(headings · paragraphs · tables · figures + bbox)"] --> CH["Stage 2: Swappable Chunker<br/>C0 Fixed · C1 Recursive · C2 Document/Section · C3 Semantic"]
    CH --> HDR["Financial Safeguards<br/>1. Prepend Contextual Header<br/>2. Repeat Table Headers + Units<br/>3. Preserve (doc, page, bbox)"]
    HDR --> OUT["Cached Chunks<br/>(chunks_<strategy>.json)"]
    OUT --> NEXT["Ready for Stage 3:<br/>Local Embedding Models"]
```

---

## 3. Chunking Candidates to Benchmark (`C0` – `C4`)

Freeze **Stage 1 (locked pre-processed JSON)**, **Stage 3 (Embedder: `st_bge_small` for fast iteration, `BGE-M3` for final confirmation)**, and **Stage 5 (Retriever: `hybrid_rrf`, no reranker)**. Swap **only** the chunker:

| ID | Strategy | How It Splits | Status in Repo | Benchmark Role |
| :---: | :--- | :--- | :---: | :--- |
| **C0** | **Fixed-Size (`fixed_v1`)** | 1,000-char sliding window, 150-char overlap, no contextual headers, raw whole tables | Implemented (`pipeline/chunkers.py`) | **Lower-bound baseline** — quantifies the cost of ignoring structure. |
| **C1** | **Recursive (`recursive_500t`)** | ~500 tokens (~2,000 chars), 15% overlap, hierarchical separators `("\n\n", "\n", ". ", " ")`, contextual headers, row-split tables (`≤ 2,400` chars) repeating headers | Implemented (`pipeline/chunkers.py`) | **Primary production candidate** — already lifted `R@1` from `0.45 → 0.65` in Story 2 PoC. |
| **C2** | **Document-Based (`docling_section` / `page_level`)** | Splits along natural document divisions: headings/sections (`Item 7`, `Note 12`) via Docling `HybridChunker` (plus `page_level` full-page control) | `page_level` implemented; Docling section chunker after Stage 1 | **Structure-first candidate** — tests whether financial section boundaries beat pure recursive splitting. |
| **C3** | **Semantic (`semantic`)** | Embeds sentences with `all-MiniLM-L6-v2` and starts a new chunk whenever consecutive cosine similarity drops `< 0.65` | Implemented (`pipeline/chunkers.py`) | **Cost vs. gain test** — checks whether extra ingest-time embedding actually beats `C1` on financial prose. |
| **C4** | **LLM-Based (Proposition Chunking)** | Prompts an LLM to rewrite text into atomic standalone propositions | **Excluded (Out of Scope)** | **Explicitly rejected for on-premise finance:** hours of local GPU time per upload, risk of mutating exact figures, and loss of strict `(page, bbox)` citation provenance. |

---

## 4. Non-Negotiable Financial Chunking Safeguards

Every production candidate (`C1`, `C2`, `C3`) must enforce these 3 rules:
1. **Contextual Header Injection:** Prepend `[Company: <Name> | Document: <File> | Section: <Heading> | Page: <N> | Type: <text|table|figure>]` to every chunk so multi-company retrieval stays disambiguated.
2. **Atomic / Header-Repeating Tables:** Never cut a Markdown table inside a row. If a table exceeds `2,400` characters, split by rows and repeat the **table header + separator + scale unit row** (`$ in millions`) at the top of every sub-table.
3. **Strict Metadata Provenance:** Every chunk must retain `(document_id, page_number, bbox, content_type)` so downstream citations are built purely from metadata—never from model-generated text.

---

## 5. Metrics to Measure

| Category | Metric | Why It Matters |
| :--- | :--- | :--- |
| **Retrieval Quality** | **Hit@1**, **Recall@5 (`≥ 0.80`)**, **Recall@20**, **MRR@10** | Proves whether chunk boundaries keep the answer and its context together. |
| **Multi-Company Accuracy** | **Co@1** (Rank #1 from the right company) | Measures the direct impact of contextual headers. |
| **Indexing Efficiency** | **Chunking Time (s)** & **Total Chunk Count** | Fewer, cleaner chunks = faster `BGE-M3` bulk embedding and smaller vector index. |
| **Reranker Efficiency** | **Avg & Max Chunk Chars / Tokens** | Oversized chunks (`page_level`) drastically slow down `bge-reranker-v2-m3`. |
| **Table Integrity** | **Table `Recall@5`** (`complex_table` bucket) | Verifies row-split tables with repeated headers outperform raw whole tables. |

---

## 6. Stage 2 Comparison Scorecard Template

| Metric | `C0` Fixed (`fixed_v1`) | `C1` Recursive (`recursive_500t`) | `C2a` Page-Level (`page_level`) | `C2b` Document / Docling Section | `C3` Semantic (`semantic`) | Winner / Target |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Chunking Time (s)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Low overhead |
| **Total Chunks** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Compact index |
| **Avg / Max Chars** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | `≤ 2,500` max |
| **Hit@1** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Highest |
| **Recall@5 (Overall)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | **`≥ 0.80`** |
| **Recall@5 (`complex_table`)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Highest |
| **Recall@20** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Highest |
| **MRR@10** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Highest |
| **Co@1 (Company Acc)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | **`≥ 0.90`** |
| **Embed Time (Frozen Embedder)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Faster indexing |

---

## 7. Quick Decision Criteria to Lock Stage 2

Lock the winning chunker and freeze its cache (`data/cache/chunks_<winner>.json`) before moving to **Stage 3 (Embedding Models)** when:
1. It achieves the highest **Recall@5** and **MRR@10** (especially on `complex_table` and `exact_number` buckets).
2. `Co@1` is `≥ 90%` on multi-company queries.
3. Max chunk length stays bounded (`~500–600` tokens) so `bge-reranker-v2-m3` (`max_length=512`) does not truncate key financial figures.
