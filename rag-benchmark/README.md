# Local Financial RAG Benchmark Documentation

This folder contains the complete, modular benchmark architecture and stage-by-stage guides for evaluating our **local on-premise Advanced RAG** system on real financial PDFs (Group 24 — Finance Visual Document RAG Assistant).

## Reading Order

| # | Document | Purpose |
| :---: | :--- | :--- |
| **00** | [00_LOCAL_RAG_BENCHMARK_ARCHITECTURE.md](00_LOCAL_RAG_BENCHMARK_ARCHITECTURE.md) | End-to-end architecture comparison (`Naive` vs. `Hybrid+OCR` vs. `Selective Multimodal` vs. `Vision-First` vs. `Oracle`), frozen 30–35 question design, and Prototype 1 pass thresholds. |
| **01** | [01_ADVANCED_RAG_COMPONENT_BENCHMARK.md](01_ADVANCED_RAG_COMPONENT_BENCHMARK.md) | 6-stage lock-and-advance ablation blueprint covering every fundamental Advanced RAG component (*Pre-Processing → Chunking → Embeddings → Vector DB → Retrieval/Reranking → LLM Response*). |
| **02** | [02_STAGE1_PREPROCESSING_BENCHMARK.md](02_STAGE1_PREPROCESSING_BENCHMARK.md) | **Stage 1 (Data Pre-Processing):** Extraction, selective OCR, financial data cleaning checklist, standardized JSON schema, and `P0`–`P3` comparison scorecard. |
| **03** | [03_STAGE2_CHUNKING_BENCHMARK.md](03_STAGE2_CHUNKING_BENCHMARK.md) | **Stage 2 (Chunking Strategies):** Fixed vs. Recursive vs. Document/Section vs. Semantic (plus why LLM proposition chunking is excluded), financial safeguards, and `C0`–`C3` scorecard. |
| **04** | [04_STAGE3_EMBEDDING_MODELS_BENCHMARK.md](04_STAGE3_EMBEDDING_MODELS_BENCHMARK.md) | **Stage 3 (Embedding Models):** Local `MiniLM` vs. `bge-small-en` vs. `multilingual-e5` vs. `BGE-M3` (CPU & GPU `fp16`), Khmer readiness, and `E0`–`E3` scorecard. |
| **05** | [05_STAGE4_VECTOR_DB_BENCHMARK.md](05_STAGE4_VECTOR_DB_BENCHMARK.md) | **Stage 4 (Vector & Keyword DB):** `numpy` exact baseline vs. `SQLite (sqlite-vec + FTS5)` vs. `PostgreSQL 17 (pgvector HNSW + GIN)`, HNSW parity (`≥ 99%`), and SQL RBAC leakage tests. |
| **06** | [06_STAGE5_RETRIEVAL_RERANKING_BENCHMARK.md](06_STAGE5_RETRIEVAL_RERANKING_BENCHMARK.md) | **Stage 5 (Pre-Retrieval, Retrieval & Reranking):** Minimal Pre-Retrieval policy, Dense vs. BM25/FTS (std vs. financial tokens) vs. Hybrid RRF, `bge-reranker-v2-m3`, and `MIN_RELEVANCE_SCORE` sweep. |
| **07** | [07_STAGE6_LLM_RESPONSE_BENCHMARK.md](07_STAGE6_LLM_RESPONSE_BENCHMARK.md) | **Stage 6 (LLM Response & Visual Grounding):** `Qwen3 4B/8B` + selective `Qwen2.5-VL` crops vs. Oracle control, strict numerical/citation/refusal rubric, and `G0`–`G4` scorecard. |

## Related Project References
- [PLAN.md](../PLAN.md) — Scope, roles, and Prototype 1 evaluation pass thresholds
- [TECH_STACK.md](../TECH_STACK.md) — Finalized on-premise stack and pipeline rules
- [LOCAL_RAG_ARCHITECTURE.md](../LOCAL_RAG_ARCHITECTURE.md) — Local models, hardware tiers, and benchmark protocol
- [STORY2_FINAL_BENCHMARK_REPORT.md](../../poc-embedding-models/STORY2_FINAL_BENCHMARK_REPORT.md) — Completed Story 2 retrieval PoC results
