# Stage 3 Benchmark Guide — Local Embedding Models

**Project:** Finance Visual Document RAG Assistant (Group 24 — Capstone I/II)  
**Parent Architecture:** [01_ADVANCED_RAG_COMPONENT_BENCHMARK.md](01_ADVANCED_RAG_COMPONENT_BENCHMARK.md)  
**Previous Stage:** [03_STAGE2_CHUNKING_BENCHMARK.md](03_STAGE2_CHUNKING_BENCHMARK.md)  
**Scope:** Benchmarking 100% local embedding models on locked financial chunks to balance **semantic financial recall (synonyms)**, **long-table context**, **Phase 2 Khmer readiness**, and **CPU/GPU throughput**.

---

## 1. Why Benchmark Embedding Models Locally?

1. **Zero Cloud APIs:** All embeddings must run on-premise (`sentence-transformers` or local Ollama).
2. **Financial Semantics vs. Hardware Cost:** A 568M-parameter multilingual model (`BAAI/bge-m3`) handles English + Khmer and 8,192-token tables, but runs ~25–30× slower on CPU than a 33M-parameter English model (`bge-small-en-v1.5`).
3. **Avoid Re-Indexing in Phase 2:** Choosing a multilingual model now prevents having to re-embed every company PDF when Khmer documents arrive in Prototype 2 ([TECH_STACK.md §7](../TECH_STACK.md)).

---

## 2. How Stage 3 Fits in the Pipeline

```mermaid
flowchart LR
    S2["Stage 2 Output<br/>Locked Chunks<br/>(chunks_<winner>.json)"] --> EMB["Stage 3: Swappable Local Embedder<br/>E0 MiniLM · E1 bge-small-en · E2 multilingual-e5 · E3 BGE-M3"]
    EMB --> NORM["L2 Normalization<br/>(Unit-length float32 vectors)"]
    NORM --> CACHE["Cached Embedding Matrix<br/>(emb_<chunker>__<embedder>.npy)"]
    CACHE --> NEXT["Ready for Stage 4:<br/>Vector & Keyword Database"]
```

---

## 3. Embedding Candidates to Benchmark (`E0` – `E3`)

Freeze **Stage 1 (Pre-Processing)**, **Stage 2 (Locked Chunker)**, **Stage 4 (`numpy` exact cosine)**, and **Stage 5 (Standalone `dense` retrieval, no reranker)**. Swap **only** the embedding model:

| ID | Model | Dim | Max Tokens | Params / Size (fp32) | Languages | Benchmark Role |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **E0** | `all-MiniLM-L6-v2` | 384 | 256 | ~22M (~90 MB) | English | Lightweight speed baseline; tests if 256-token truncation hurts financial tables. |
| **E1** | `BAAI/bge-small-en-v1.5` | 384 | 512 | ~33M (~133 MB) | English | Strong English-only fast baseline (great for CPU dev iteration). |
| **E2** | `intfloat/multilingual-e5-base` *(uses `query:` / `passage:` prefixes)* | 768 | 512 | ~278M (~1.1 GB) | 100+ (incl. Khmer) | Mid-size multilingual alternative if `BGE-M3` is too heavy on small servers. |
| **E3** | `BAAI/bge-m3` *(Ollama or `sentence-transformers`)* | 1024 | 8,192 | ~568M (~2.3 GB) | 100+ (incl. Khmer) | **Primary production candidate** — long tables + Phase 2 Khmer + optional sparse mode. |

---

## 4. Scientific Controls & Rules

1. **L2-Normalize Every Vector:** Ensure cosine similarity = dot product identically across all models.
2. **Respect Model Prefixes:** Apply `query: ` / `passage: ` prefixes for `multilingual-e5-base` (required by its training objective); do not apply them to `BGE-M3`.
3. **Profile Indexing & Querying Separately:**
   - **Index-time:** Measure bulk encoding throughput (`chunks/sec`), total time, and peak RAM/VRAM in a dedicated process.
   - **Query-time:** Measure single-query embedding latency (`Avg` and `P95` ms) after 1 warm-up query.
4. **Compare `sentence-transformers` vs. Ollama (for `BGE-M3`):** Record both CPU and GPU (`fp16`) throughput so server sizing in [LOCAL_RAG_ARCHITECTURE.md](../LOCAL_RAG_ARCHITECTURE.md) is grounded in real numbers.

---

## 5. Metrics to Measure

| Category | Metric | Why It Matters |
| :--- | :--- | :--- |
| **Semantic Accuracy** | **Recall@5 (`≥ 0.80`)**, **Recall@20**, **MRR@10** (Overall & **Synonyms** bucket) | Core job of dense embeddings: matching *revenue ↔ net sales*, *CapEx ↔ equipment purchases*. |
| **Multi-Company Accuracy** | **Co@1** | Checks if the embedding space separates companies cleanly. |
| **Index Speed** | **Throughput (chunks/sec)** & **Total Index Time (min)** | Determines RQ background worker sizing on upload. |
| **Query Speed** | **Single-Query Embed Latency (ms)** | Must stay well under the `15 s` end-to-end `P95` budget. |
| **Resource Footprint** | **Peak RAM / VRAM (GB)** & **Vector Storage (MB per 1,000 chunks)** | Ensures fit on 4–16 GB laptops and company servers. |

---

## 6. Stage 3 Comparison Scorecard Template

| Metric | `E0` `MiniLM-L6` | `E1` `bge-small-en` | `E2` `multilingual-e5` | `E3` `BGE-M3` (CPU) | `E3` `BGE-M3` (GPU `fp16`) | Target / Winner |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dimensions / Max Tokens** | `384 / 256` | `384 / 512` | `768 / 512` | `1024 / 8192` | `1024 / 8192` | Long-table ready |
| **Khmer Support (Phase 2)** | No | No | Yes | Yes | Yes | **Required** |
| **Hit@1 (Dense)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Highest |
| **Recall@5 (Overall)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | **`≥ 0.80`** |
| **Recall@5 (`synonym`)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Highest |
| **Recall@20** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Highest |
| **MRR@10** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Highest |
| **Index Speed (chunks/sec)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Faster worker |
| **Query Embed Latency (ms)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | `< 200 ms` GPU / `< 2.5 s` CPU |
| **Peak RAM / VRAM (GB)** | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | *[TBD]* | Fits target tier |
| **Vector Size (MB / 1k ch)** | `~1.5 MB` | `~1.5 MB` | `~3.0 MB` | `~4.0 MB` | `~4.0 MB` | Lightweight |

---

## 7. Decision Criteria to Lock Stage 3

Lock the winning embedding model (and set `EMBEDDING_MODEL` in `.env.example`) when:
1. It meets multilingual requirements for **Phase 2 Khmer** without re-indexing.
2. Dense **Recall@20** feeds a strong candidate pool into Stage 5 Hybrid RRF + Reranker.
3. Index time fits asynchronously inside the RQ worker and query latency stays well within budget.
