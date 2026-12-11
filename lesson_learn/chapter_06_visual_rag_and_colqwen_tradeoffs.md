# Chapter 6 — Visual Document RAG: Selective VLM Cropping vs. Vision-First (`ColPali` / `ColQwen2`)

## 1. What Are `ColPali` and `ColQwen`?
Instead of parsing PDFs into text chunks, **Vision-First RAG** renders every page as a PNG image and encodes it into **hundreds of visual patch vectors per page** (using `PaliGemma` in `ColPali`, or `Qwen2-VL / Qwen2.5-VL` in `ColQwen2`), then retrieves pages via ColBERT-style **`MaxSim`** late interaction.

## 2. What Our 450-Page Cross-Story Benchmark Proved (Story 2 vs. Story 3)
Comparing our Story 2 Hybrid Text RAG against Pair C's Story 3 `ColQwen2` (4-bit NF4) on the exact same 7 financial PDFs (`450` pages) and 24 questions ([CAPSTONE_CROSS_STORY_COMPARISON.md](../../poc-embedding-models/CAPSTONE_CROSS_STORY_COMPARISON.md)) revealed a clear engineering trade-off:

| Dimension | Story 2 (Hybrid Text/Table RAG) | Story 3 (Vision-First `ColQwen2`) |
| :--- | :--- | :--- |
| **Index Disk Size (`450p`)** | **`6.03 MB`** (`13.8×` smaller!) | `83.02 MB` index + `142.1 MB` PNGs |
| **VRAM Required for Retrieval** | **`0.0 GB`** (runs on CPU too) | `2.93 GB` VRAM (4-bit GPU; FP16 OOMs 4 GB) |
| **Scanned-Page Retrieval** | `25%` without OCR *(fixed by Story 1 OCR)* | **`100%`** (no OCR needed) |
| **Chart Slide Retrieval** | **`100%` (`5/5`)** via slide titles/captions! | **`100%` (`5/5`)** |
| **Full-Page VLM QA (`qwen2.5vl:3b`)** | N/A *(uses `Qwen3` on clean text/tables)* | **`30.0%` strict QA** (`6/20`) at `768 px` |

## 3. The Big Surprise: Full-Page VLM Reading Was the Bottleneck
`ColQwen2` retrieved the right page **`95%`** of the time—yet end-to-end strict QA was only **`30%`**.
- **Why?** To avoid Out-Of-Memory (OOM) on a 4 GB laptop GPU, full pages had to be shrunk to **`768 px`**. Shrinking a dense financial statement to `768 px` blurs small numbers and table columns, causing `qwen2.5vl:3b` to either falsely refuse (`NOT_COVERED`) or misread columns and charts.
- Meanwhile, Story 2 located **all 5/5 chart slides (`100%`)** using just lightweight text titles/captions!

## 4. The Winning Production Architecture (Story 1 + Story 2 + Selective VLM)
- **Defer full end-to-end `ColQwen` to Phase 2.**
- Use **Story 1 (`Docling + Tesseract OCR`) + Story 2 (`BGE-M3 + FTS + RRF + Reranker`)** as the lightweight, high-precision core backbone.
- Call **`Qwen2.5-VL` selectively** *only* when a Top-5 hit is a chart, complex figure, or low-confidence scan—and pass a **high-resolution cropped region (`≤ 1024 px`)**, never a blurry shrunk full page!

## 5. Key Takeaways to Remember
1. **High visual retrieval (`95%`) doesn't help if your VLM can't read a blurry `768 px` full page.**
2. **Cropping a chart/table before calling the VLM** gives sharper numbers at lower VRAM cost.
3. **Never call a VLM on every page**—route visually only when needed.
