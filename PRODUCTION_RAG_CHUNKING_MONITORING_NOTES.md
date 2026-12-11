# Production RAG: Chunking, Retrieval, Evaluation & Monitoring (2026) — Reference Notes & Mapping to Group 24

**Source Article:** *Building Production RAG: Architecture, Chunking, Evaluation & Monitoring (2026 Guide)* by PremAI (Mar 17, 2026)  
**Purpose:** Structured Markdown reference for Group 24's chunking upgrade (`v2`), frozen evaluation benchmark, and backend architecture defense.

---

## 1. Core Thesis & 9-Stage Pipeline

> **80% of RAG failures trace back to the ingestion and chunking layer, not the LLM.**

```mermaid
flowchart LR
    A[1. Ingest & Parse<br/>Tables + Metadata] --> B[2. Chunking<br/>Recursive / Hierarchical]
    B --> C[3. Embed<br/>BGE-M3 1024d]
    C --> D[4. Hybrid Search<br/>Vector + BM25 + RRF]
    D --> E[5. Rerank<br/>Top 20 -> Top 5]
    E --> F[6. Context Assembly<br/>Source Tags + Ordering]
    F --> G[7. LLM Generation<br/>+ Streaming]
    G --> H[8-9. Eval, Latency<br/>& Drift Monitoring]
```

Five root causes of the PoC → Production gap:
1. Naive chunking splitting semantic units across boundaries
2. Dense-only retrieval missing exact keywords/codes
3. No reranking (cosine order ≠ true relevance order)
4. No frozen evaluation framework to catch regressions
5. No production monitoring (silent drift until users complain)

---

## 2. Stage 1–2: Parsing & Chunking Strategy (With 2026 Benchmarks)

### Structured Table Formatting
Never embed raw tables as flat prose. Format every table chunk with **source, page, and header row**:
```text
Table: Q3 Revenue by Region (Source: Q3_report.pdf, Page 12)
Region | Revenue ($M) | YoY Change
North America | 142.3 | +18%
```

### Six Chunking Strategies Compared

| Strategy | How It Works | Key Benchmark / Trade-Off | Best For |
| :--- | :--- | :--- | :--- |
| **Fixed-Size** | 400–512 tokens + 10–20% overlap | Cuts mid-explanation on complex docs; overlap mainly helps dense retrieval, not sparse | FAQs, tickets, news |
| **Recursive *(Production Default)*** | Splits in priority order `["\n\n", "\n", ". ", " ", ""]` | **Feb 2026 benchmark:** Recursive 512-token hit **69% accuracy**, beating semantic chunking by **+15 points** (semantic fragmented into 43-token pieces) | Technical docs, reports, manuals |
| **Semantic** | Splits where adjacent sentence embedding similarity drops | High faithfulness (79–82% in clinical study), but expensive (200–300 embed calls per doc) and risks over-fragmentation | Legal contracts, medical protocols |
| **Proposition** | LLM extracts atomic single-fact statements | Highest precision on factoids, but expensive (LLM call per doc) & inflates chunk count | Factoid knowledge bases |
| **Document-Level** | Embed whole document without splitting | Avoids unnecessary fragmentation | Short FAQs / tickets |
| **Hierarchical (Parent-Child)** | Index small child chunks (200 tokens); return full parent chunk (2,000 tokens) to LLM | Combines sharp retrieval with rich generation context; extra storage cost | Multi-topic long documents |

> **Semi-Permanent Rule:** Test chunking strategies empirically on a **frozen 50–100 query set** before committing—changing chunking later requires re-embedding the entire corpus.

---

## 3. Stage 3–5: Embeddings, Hybrid Retrieval & Reranking

### Embedding Model Selection (2026 Landscape)
| Model | Context | Dims | Hosting | Notes |
| :--- | :---: | :---: | :--- | :--- |
| `voyage-3-large` | 32K | 1,024 | Cloud API | Top MTEB retrieval, `$0.06 / 1M` tokens |
| `text-embedding-3-large` | 8K | 3,072 | Cloud API | Strong general English, `$0.13 / 1M` tokens |
| **`BAAI/bge-m3`** | **8K** | **1,024** | **Self-hosted** | **Top open-source multilingual option for private/on-prem data** |
| `E5-large-v2` (quantized) | 512 | 1,024 | Self-hosted | Fast CPU (~10 ms), shorter 512-token window |

### Vector DB & Hybrid Retrieval
- **`pgvector`:** Strong choice when your corpus is under a few million chunks and you already run PostgreSQL (eliminates a separate DB dependency).
- **Hybrid RRF (`k = 60`):** Combine Dense + BM25; tune weights based on query mix (e.g., `0.6` dense / `0.4` sparse default; increase sparse weight for code/number-heavy domains).
- **Pre-filter metadata/RBAC inside retrieval** — never post-filter after search.
- **Query expansion (HyDE / Rewriting):** Adds 200–400 ms + 1 LLM call; use selectively for complex exploratory queries only.

### Stage 5: Cross-Encoder Reranking (Highest-ROI Upgrade)
- Typically improves precision by **+10–30%**.
- Standard pattern: **Retrieve 20 candidates → Rerank → Return Top 5** to the LLM.
- **`BAAI/bge-reranker-v2-m3`:** Top self-hosted multilingual reranker (`~30 ms/query` on GPU).

---

## 4. Stage 6–9: Context Assembly, Evaluation, Latency & Monitoring

### Stage 6: Context Assembly & Prompt Design
- **Counter Recency Bias:** Reverse the Top-5 reranked chunks so **Rank #1 (most relevant) is placed last**, right before the question.
- **Source Attribution:** Prefix each context block with `[Source: ... | Section: ...]`.
- **Context Cap:** Keep assembled context **under 8K tokens** (longer context degrades accuracy even on large-window models).

### Stage 7: Evaluation Framework
- **Separate Retriever vs. Generator metrics:** `Context Precision`, `Context Recall`, `MRR`, `NDCG@k` vs. `Faithfulness`, `Answer Relevance`, `Answer Correctness`.
- **Minimum eval set:** **50–100 manually curated queries** (below 50 has high variance). **Freeze the eval set** while iterating so improvements are real, not dataset drift.
- **CI/CD Quality Gates:** Fail builds if `faithfulness < 0.85` or `context_precision < 0.75`.

### Stage 8: Latency Budget & Optimization
- **Target end-to-end budget:** `< 2 s` (Query embed `20–50 ms` + Vector `5–30 ms` + BM25 `5–20 ms` + GPU Rerank `30–100 ms` + LLM `500 ms–3 s`).
- **Levers:** Run dense + BM25 in **parallel (`asyncio.gather`)**, add **semantic caching**, stream tokens, and keep `k_rerank` tight (3–5 chunks).

### Stage 9: Production Monitoring & Alert Thresholds
| Metric | Warning | Critical | What It Catches |
| :--- | :---: | :---: | :--- |
| Retrieval latency (p99) | `> 200 ms` | `> 500 ms` | Index bloat / slow embedding |
| LLM latency (p99) | `> 3 s` | `> 6 s` | GPU contention / oversized context |
| Zero-result retrieval rate | `> 5%` | `> 15%` | Corpus coverage gaps / tokenizer mismatch |
| Sampled faithfulness | `< 0.80` | `< 0.70` | Hallucinations / stale index |
| Embedding error rate | `> 1%` | `> 5%` | Model server failures |

- **Drift Detection:** Watch **average Top-1 similarity / reranker score** over time—a steady downward trend signals query/corpus drift.

---

## 5. Common Failure Modes & Quick Fixes

| Symptom | Root Cause | Fix |
| :--- | :--- | :--- |
| Right document, wrong section | Chunks too large; answer buried in noise | Shrink chunk size (~500 tokens) or use parent-child chunking |
| Misses obvious relevant docs | Lexical/synonym mismatch | Use Hybrid (Dense + BM25) |
| High faithfulness, still wrong answer | Stale / outdated document in index | Check ingestion freshness & hash-based re-indexing |
| Unpredictable latency spikes | Reranker/embedding overload | Enforce p99 monitoring + timeout fallback |
| Great in testing, poor in production | Test set doesn't reflect real users | Harvest & label real failed user queries |

---

## 6. Direct Mapping to Group 24's Chunking v2 & Backend Build

| PremAI 2026 Recommendation | How Group 24 Applies It |
| :--- | :--- |
| **Recursive ~512-token chunking** (beat semantic by +15%) | Upgrade `poc-embedding-models` from `1,000 chars` (~220 tokens) → **Recursive ~500 tokens (~2,000 chars), 15% overlap**, matching [TECH_STACK.md](../docs/TECH_STACK.md). |
| **Structured table chunks with source + header** | Prepend `[Company \| Source \| Page \| Type]` to every chunk, filter `< 60`-char junk tables, and split oversized tables (`> 2,400 chars`) by row while **repeating the Markdown header row**. |
| **`pgvector` + `BGE-M3` + `bge-reranker-v2-m3` (20 → 5)** | Already locked in [TECH_STACK.md](../docs/TECH_STACK.md) and validated in [retrieval-findings.md](retrieval-findings.md) (`Recall@5: 0.70 → 0.85`). |
| **Reverse Top-5 order in LLM prompt** | Easy zero-cost upgrade in `backend/app/generation/` so Rank #1 evidence sits closest to the user question. |
| **Freeze a 50-query eval set** | Expand `test_queries.json` to **50 frozen queries** (5 buckets × 10, including `NOT_COVERED`) before running the Chunking v1 vs. v2 A/B test for our Capstone advisor. |
