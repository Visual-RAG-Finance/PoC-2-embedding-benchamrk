# Benchmark 4: Cross-Encoder Rerankers & `NOT_COVERED` Gating

**Project:** Finance Visual Document RAG Assistant (Group 24)  
**Purpose:** Explain *what* a reranker is (Cross-Encoder vs. Bi-Encoder), *why* it serves two critical jobs in our system, and *how* we evaluate accuracy, latency, and `MIN_RELEVANCE_SCORE`.

---

## 1. What Is a Reranker?
- **Stage 1 (Bi-Encoder `bge-m3` + BM25):** Fast screener that encodes query and chunks *separately* to narrow 3,960 chunks → **Top 20 candidates**.
- **Stage 2 (Cross-Encoder Reranker):** Careful reader that takes **`[query + chunk]` together as one input**, applies full word-to-word attention across both, outputs one relevance score, and selects the **Top 5** for the Answer LLM.

---

## 2. Why We Benchmark Rerankers (Two Jobs in Group 24)
1. **Accuracy Promotion (`Hit@20 → Recall@5`):** Hybrid Search often finds the right financial page at Rank #6–#15 (e.g., `q07` Form 10-K at Rank #11). The reranker promotes it into Top 5. In our initial PoC, `bge-reranker-v2-m3` jumped **`Recall@5` from `0.70` → `0.85` (+15%)** and `exact_code` to **`1.00`**.
2. **Strict Grounding Gate (`MIN_RELEVANCE_SCORE`):** Our product blocks ungrounded answers. If the **highest** reranker score among the Top 20 is below `MIN_RELEVANCE_SCORE`, we **skip the LLM** and return `NOT_COVERED` + the 3 closest document summaries.
3. **Latency Reality Check:** Un-truncated 4,000-char tables caused `bge-reranker-v2-m3` on CPU to take **48.4 s/query**—so we must benchmark **`max_length=512`**, a lightweight CPU rival, and **GPU `fp16`**.

---

## 3. What We Benchmark (Competitors & Technology)

| Competitor | Architecture & Library | Params / Size | Multilingual? | Key Test Settings |
| :--- | :--- | :---: | :---: | :--- |
| **`none`** *(Baseline)* | Pass-through Stage-1 Hybrid RRF order | — | — | Top 5 directly |
| **`BAAI/bge-reranker-v2-m3` ★ *(Target)*** | Cross-Encoder (XLM-RoBERTa) · `sentence-transformers` (`CrossEncoder`) | 568M (~2.3 GB) | **Yes (100+)** | `max_length=512` on CPU; `fp16` on GPU |
| **`cross-encoder/ms-marco-MiniLM-L-6-v2`** | Cross-Encoder (MiniLM-L6) · `sentence-transformers` (`CrossEncoder`) | 22M (~90 MB) | No (English) | Fast CPU baseline (~100 ms/query) |

### Definition & How Each Competitor Works
- **`none` (No Reranker — Stage-1 Baseline):** Takes the Top-5 chunks directly from Stage-1 Hybrid RRF without any second-stage rescoring. Adds `0 ms` latency and `0 GB` RAM, serving as the baseline to measure how much accuracy a reranker actually adds.
- **`BAAI/bge-reranker-v2-m3` (Multilingual Cross-Encoder):** A 568M-parameter XLM-RoBERTa Cross-Encoder. For each of the Top-20 candidates, it concatenates `[CLS] query [SEP] chunk [SEP]` into one sequence, runs full cross-attention between every query word and every chunk word, and outputs a single relevance score. Supports 100+ languages (including Khmer); we cap `max_length=512` on CPU (and use `fp16` on GPU) to keep latency practical.
- **`cross-encoder/ms-marco-MiniLM-L-6-v2` (Lightweight English Cross-Encoder):** Uses the exact same `[query, chunk]` Cross-Encoder mechanism, but on a tiny 22M-parameter 6-layer MiniLM model trained on MS MARCO web search pairs. Runs ~50–100× faster on CPU (~100 ms/query) with ~10× less RAM, providing a clear speed-vs.-multilingual accuracy trade-off against `bge-reranker-v2-m3`.

---

## 4. Controlled Test Setup & Metrics
- **Held Fixed:** Chunker = `recursive_500t`, Embedder = `BAAI/bge-m3`, Stage-1 Retriever = `hybrid_rrf` (identical Top-20 candidates per query).
- **Metrics Evaluated:**
  - **Promotion Lift:** Before vs. after **`Recall@1`**, **`Recall@5`**, and **`MRR@10`**.
  - **`NOT_COVERED` Calibration:** Compare Top-1 reranker scores on **Answerable** queries vs. **Unanswerable (`NOT_COVERED`)** queries to empirically pick `MIN_RELEVANCE_SCORE`.
  - **Query-Time Hardware Footprint (isolated process):** Peak RAM (`psutil`), Peak VRAM (`torch.cuda`), Avg & P95 rerank latency (ms) on **CPU vs. GPU**.

---

## 5. Expected Outcome & Decision
- **`bge-reranker-v2-m3`** delivers the highest multilingual `Recall@5` and cleanest `NOT_COVERED` separation, running in `< 1–2 s` on the company **GPU server (`fp16`)** (~`1.3–1.8 GB` VRAM).
- Capping **`max_length=512`** (and/or testing `ms-marco-MiniLM` on English-only dev laptops) gives our team a fast local development workflow without blocking on 48 s CPU passes.
