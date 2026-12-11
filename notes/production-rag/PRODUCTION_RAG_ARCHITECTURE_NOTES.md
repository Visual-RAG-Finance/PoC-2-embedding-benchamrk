# Production RAG Architecture — Reference Notes & Mapping to Group 24

**Source Article:** *The Production RAG Architecture Nobody Teaches: A Complete Guide to Building Enterprise-Grade Retrieval Systems* by Sitanand (Dec 1, 2025)  
**Purpose:** Structured Markdown study & architecture reference for Group 24's Finance Visual Document RAG Assistant (Capstone I/II defense and backend design).

---

## 1. Core Mindset: RAG Is a Distributed System, Not a Linear Script

Tutorials present RAG as a single linear script (`chunk → embed → search → LLM`). In production, **ingestion, retrieval, generation, and orchestration scale independently, fail differently, and run on different timelines**.

```mermaid
flowchart TB
    subgraph S1["1. Ingestion Pipeline (Async / Background)"]
        I1[Parse PDF / OCR / Tables] --> I2[Structure-Aware Chunking]
        I2 --> I3[Embed + Metadata Enrichment]
        I3 --> I4[(Vector + Keyword Index)]
    end

    subgraph S2["2. Retrieval Engine (Latency-Sensitive)"]
        R1[User Query] --> R2[Pre-Filter Permissions / Scope]
        R2 --> R3[Hybrid Search: Dense + BM25/FTS]
        R3 --> R4[RRF Merge -> Cross-Encoder Rerank]
    end

    subgraph S3["3. Generation Engine (GPU / Cost-Sensitive)"]
        G1[Context Shaping] --> G2[LLM Inference]
        G2 --> G3[Grounding / Citation Check]
    end

    subgraph S4["4. Orchestrator Layer"]
        O1[Routing, Fallback, Retries, Cost & Policy Control]
    end

    S4 --> S2
    I4 --> S2
    S2 --> S3
    S3 --> S4
```

### The Four-Service Architecture Pattern

| Service | Responsibility | Scaling / Timing | Key Failure Modes |
| :--- | :--- | :--- | :--- |
| **1. Ingestion Pipeline** | Parse PDFs/OCR/tables, chunk, embed, attach metadata (source, page, security tags), write to index | **Asynchronous** (background job queue + workers) | Silent chunk-size drift, embedding version skew, partial writes on crash, unnecessary re-embedding |
| **2. Retrieval Engine** | Embed query, apply access/tenant filters, run hybrid search (dense + keyword), fuse (RRF), rerank | **Real-time / latency-sensitive** (target `< 200 ms` p99 at scale) | Lost-in-the-middle, embedding drift, post-filter under-retrieval, filter bypass across branches |
| **3. Generation Engine** | Assemble prompt, manage context budget, run LLM inference, stream response, verify grounding | **GPU / inference bottleneck** | Context overflow, hallucinations despite grounded context, runaway token costs |
| **4. Orchestrator Layer** | Coordinate retrieval → vision/tools → generation, enforce refusal/grounding rules, control latency & cost | Request lifecycle / stateful control flow | Excess loops/calls increasing latency, poor fallback handling |

---

## 2. Six Hidden Failure Modes of Production RAG

These failures rarely crash the app—they **silently degrade answer quality** or leak data:

| # | Failure Mode | What Goes Wrong | Detection | Production Fix |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Lost in the Middle** | LLMs attend strongly to the start and end of context, ignoring relevant chunks placed in the middle. | **Position-bias testing:** shuffle chunk order and check if answers change. | Send fewer, higher-precision chunks; use a **Cross-Encoder reranker**; optional iterative retrieval. |
| **2** | **Embedding Drift & Version Skew** | Query pipeline switches to a new embedding model while old chunks stay in the old vector space → cosine scores become meaningless. | Log embedding model version on chunks & queries; monitor mean scores on a fixed regression test set. | Re-embed the entire corpus; use **blue-green index deployment** (build new index in parallel, validate, then cut over). |
| **3** | **Chunk Boundary Issues** | Fixed-size splitting cuts tables or multi-sentence legal/financial clauses in half, dropping exceptions or headers. | Manual error audits on table/clause queries. | **Document-structure-aware chunking** (keep tables atomic), semantic chunking, **chunk metadata enrichment** (inject section/document headers). |
| **4** | **Multi-Tenant Isolation Failures** | Filter bypass (vector filtered, keyword unfiltered), batch reranking leakage, or "noisy neighbor" dominating ANN graph. | Audit logs comparing retrieved tenant IDs vs. requester; automated cross-tenant leakage tests. | **Defense in depth:** enforce filters at *every* stage (dense, keyword, rerank, output); separate indexes for high-security tenants. |
| **5** | **Index Staleness & Partial Updates** | A document updates or fails mid-ingestion, leaving half old chunks + half new chunks in the index. | Track ingestion job state + document version IDs. | **Versioning & atomic cutover** (write new version chunks, switch active pointer only when 100% complete); show timestamps. |
| **6** | **Permission & Access Control Violations** | **Post-filtering** (retrieve Top 100, then drop unauthorized docs) causes under-retrieval when 95 of 100 hits are inaccessible. | Automated RBAC retrieval tests (unauthorized user must get 0 restricted chunks). | **Pre-filtering inside retrieval** (apply permission filters directly in SQL/index search, never after). |

---

## 3. Production Optimization Strategies

1. **Hybrid Dense + Sparse Retrieval (RRF `k = 60`)**
   - Dense vectors capture semantics/synonyms; BM25/FTS catches exact IDs, codes, and numbers (`JIRA-12345`, `10-K`, `(4,890)`).
   - Reciprocal Rank Fusion merges rank positions cleanly without score calibration, typically improving recall by **15–30%**.
2. **Two-Stage Retrieval with Cross-Encoder Reranking**
   - Stage 1 (fast Bi-Encoder + BM25) narrows thousands/millions of chunks → Top 20–100.
   - Stage 2 (accurate Cross-Encoder) scores `[query, chunk]` pairs together → Top 5–10 (typically +20–40% precision@k).
3. **Query Rewriting & HyDE (Selective)**
   - Rewriting expands vague user queries with context/entities; **HyDE** generates a hypothetical answer document and embeds it.
   - Adds 500–1,500 ms + extra LLM cost—use **selectively** only when standard retrieval fails.
4. **Multi-Layer Caching**
   - Layer 1: Exact query match (Redis)
   - Layer 2: Query embedding cache
   - Layer 3: Semantic response cache (cosine similarity ≥ 0.95)
   - Layer 4: LLM prompt prefix caching
   - *Crucial:* Must invalidate cached answers whenever an underlying source document is updated or permissions change.
5. **Proposition-Based Chunking**
   - Uses an LLM at ingest time to decompose paragraphs into atomic single-fact sentences. High factual precision, but 2–3× ingestion cost (best for specialized text, not numeric financial tables).
6. **Continuous Evaluation & Monitoring**
   - Track **Retrieval** (`Recall@K`, `Precision@K`, `MRR`), **Generation** (`Faithfulness`, `Answer Relevance`), and **Operations** (`P95 latency`, `error rate`, `cost/query`) against a growing regression test set + human-in-the-loop review.

---

## 4. Economics of Production RAG

| Cost Center | Cloud / API Behavior at Scale | Optimization Strategies |
| :--- | :--- | :--- |
| **Embeddings** | Looks cheap once, but explodes on frequent document updates / re-indexing. | **SHA-256 content-hash change detection** (never rely on timestamps); batching; **self-hosted open models (`BGE-M3`)**. |
| **Vector & Text Storage** | 10M × 1536-dim float32 ≈ 60 GB vectors + ~20 GB text + index overhead. | Scalar quantization (`int8`, 4× smaller) or `halfvec` (`fp16`, 2× smaller); gzip text; hot/cold tiered storage. |
| **LLM Inference** | Dominates cloud bills (`$10–$30 / 1M tokens`). | Smart model routing (small vs. large LLM), prompt caching, continuous batching (**vLLM**), or **on-premise self-hosting**. |
| **Hidden TCO** | Engineering maintenance, observability, backups, security/compliance audits. | Keep architecture simple, explicit, and observable from day one. |

---

## 5. Debugging Production RAG Failures

1. **Regression Baselines:** Maintain a diverse labeled test set (single-fact, multi-hop, exact match, and *"not covered / I don't know"* queries). Every production bug becomes a permanent test case.
2. **Component-Level Isolation:**
   - Test **Retrieval alone** → did the right chunks return?
   - Test **Generation alone** (feed ground-truth chunks directly) → if it succeeds with manual context, the bug is in retrieval; if it still fails, the bug is in the prompt or LLM.
3. **Structured Logging / Trace IDs:** Assign a unique trace/request ID per query and log retrieved chunk IDs + scores, reranker scores, assembled prompt, and final validated output.
4. **Control Non-Determinism:** Set `temperature = 0` in production; for probabilistic failures, run batch/repeated evaluations and inspect failure distributions.

---

## 6. Three Illustrative War Stories & Lessons

| War Story | Root Cause | Fix & Engineering Lesson |
| :--- | :--- | :--- |
| **1. The $67,000 Cloud Bill** | Timestamp clock skew triggered daily re-embedding of static legal documents. | Use **SHA-256 content hashes** for change detection + real-time cost/job alerts. |
| **2. Midnight Index Corruption** | Nightly re-index crashed halfway, mixing old and new embedding model vectors in one index. | Never update indexes in place; use **blue-green index builds** + validation before cutover. |
| **3. The Lost Clauses** | Fixed-size chunking split a 3-page indemnification section, separating the obligation from its exception. | Use **structure-aware chunking** + section/clause metadata enrichment. |

---

## 7. How This Maps to Group 24's Finance Visual Document RAG Assistant

| Production Pattern (Article) | Group 24 Status | Exact Mapping in Our Project ([TECH_STACK.md](../docs/TECH_STACK.md) & [LOCAL_RAG_ARCHITECTURE.md](../docs/LOCAL_RAG_ARCHITECTURE.md)) |
| :--- | :---: | :--- |
| **Async Ingestion Service** | **Adopted** | FastAPI uploads PDF → Redis + **RQ Worker** runs PyMuPDF, Docling, Tesseract OCR, VLM figure descriptions, and `BGE-M3` embeddings asynchronously. |
| **Pre-Filtered Access Control (No Post-Filter Leakage)** | **Adopted** | **SQL RBAC** (`document_access`, `document_user_grants`, `document_group_grants`, `collections`) enforced *inside* both `pgvector` and PostgreSQL FTS SQL queries—never post-filtered. |
| **Hybrid Search (RRF `k=60`) + Cross-Encoder Reranking** | **Adopted & Proven** | `BGE-M3` + Keyword + RRF + `bge-reranker-v2-m3` lifted `Recall@5` from `0.70 → 0.85` and `Co@1` to `0.95` in [retrieval-findings.md](retrieval-findings.md). |
| **Self-Hosted Models (Privacy & Zero Token Bills)** | **Adopted** | 100% on-premise (`BGE-M3`, `bge-reranker-v2-m3`, `Qwen3`, `Qwen2.5-VL` via Ollama / vLLM). Nothing leaves the company network. |
| **Hallucination Verification & Refusal** | **Adopted** | Two-gate strict grounding (`MIN_RELEVANCE_SCORE` before LLM + `NOT_COVERED` detection + backend chunk-ID citation check before SSE delivery). |
| **LangGraph / LangSmith** | **Intentionally Deferred** | Built with **direct Python libraries** (no LangChain/LangGraph) and **local Python logging** (LangSmith cloud violates on-premise privacy). |
| **Multi-Tenant SaaS Isolation** | **Different Model** | Single-company **on-premise installation** per company; isolation is **within-company RBAC** (company-wide vs. restricted grants) rather than cross-company SaaS tenants. |
| **High-Value Additions to Adopt in Backend Build** | **Recommended** | 1. **SHA-256 file hashing** to prevent duplicate PDF ingestion.<br>2. **Log `embedding_model` version** on chunks/documents.<br>3. **Atomic status flip** (`processing → ready` only after all pages/chunks/vectors commit).<br>4. **Chunk header enrichment** (`[Company / Document | Section | Page]`) to prevent cross-company confusion.<br>5. **Component-level trace logging** (saved retrieval scores + rerank scores per message for debugging). |
