# Chapter 8 — Local Hardware Reality, Profiling & Scientific Benchmarking

## 1. The Hardware Reality Check (Why Our Benchmark Took 76 Minutes!)
One of the most valuable hands-on lessons happened when running our own benchmark on a CPU-only Tier C laptop (`i5-13420H`, `16 GB` RAM, `cuda_available: false`):
- Embedding `2,161` chunks (`recursive_500t`) with **`ollama_bge_m3` (568M params)** on CPU took **`4,571.6 s` (~76 minutes)** at **`0.47 chunks/sec`**, and each query took `~2.15 s` just to embed!
- Switching to **`st_bge_small` (33M params)** on the exact same CPU embedded `3,960` chunks in **`4 min 30 s`** (`~14.7 chunks/sec`, **~31× faster**) with **`20.1 ms`** query latency (**~118× faster**).
- **Lesson:** Use a lightweight model (`st_bge_small`) for **fast dev iteration**, cache every chunk/embedding artifact in `data/cache/`, and validate final production configs with `BGE-M3` on **GPU (`fp16`)** (where 76 min drops to ~1–3 min).

## 2. Quadratic Attention ($O(n^2)$) & `max_length=512` Optimization
Transformer self-attention scales quadratically with sequence length:
- On CPU, un-truncated `bge-reranker-v2-m3` took **`48.4 s/query`**.
- Capping `CrossEncoder` at `max_length=512` immediately cut CPU latency to **`29.4 s/query`** while lifting `Hit@5` (`65% → 70%`).
- On a company GPU server in `fp16` (~1.5 GB VRAM), that same rerank drops to **`< 1 s/query`**, easily fitting our `P95 ≤ 15 s` target.

## 3. How to Run a Scientifically Defensible RAG Benchmark
From building our modular benchmark suite ([docs/rag-benchmark/](../rag-benchmark/README.md)), we learned 5 golden rules:
1. **Freeze Inputs First:** Lock the PDFs and labeled `questions.json` before iterating so improvements are real, not dataset drift.
2. **One Variable at a Time (Lock-and-Advance):** Freeze 5 stages and swap only 1 component (*Pre-Processing → Chunking → Embeddings → Vector DB → Retrieval/Rerank → LLM*) so you know *which* change caused the gain.
3. **Isolate Memory Profiling:** Measure **index-time** RAM/VRAM and **query-time** RAM/VRAM in **separate OS processes**.
4. **Always Run an Oracle Control (`Arch O`):** Feed the gold page directly to the LLM so you can prove whether a wrong answer was a **Retrieval failure** or an **LLM/VLM reading/math failure**.
5. **Grade Financial Answers Strictly:** A financial answer is only right if **all 4** match: **value (with sign) + currency + unit (`millions`) + reporting period (`FY2024`)**, backed by a valid `(document, page)` citation.

## 4. Key Takeaways to Remember
1. **Always profile on real hardware early**—estimates lie, and CPU vs. GPU can differ by 30×–60×.
2. **Cache intermediate artifacts** (extracted JSONs, chunks, embeddings) so retrieval/reranker experiments run in seconds instead of hours.
3. **Never ship a RAG change without measuring Recall@5, Numerical Accuracy, Citation Accuracy, Refusal Rate, and P95 Latency.**
