# Lessons Learned — Finance Visual Document RAG Assistant (Group 24)

This folder captures the practical engineering, AI, and research lessons learned while designing, building, and benchmarking our **100% local, on-premise Finance Visual Document RAG Assistant**.

Each chapter is written in plain language with **real numbers and real bugs from our own project**, so you can revise quickly and defend every design choice at Capstone I & II.

## Chapters

| Chapter | File | What You Will Learn |
| :---: | :--- | :--- |
| **01** | [chapter_01_on_premise_architecture_and_privacy.md](chapter_01_on_premise_architecture_and_privacy.md) | On-premise privacy rules, SSO (Keycloak), Ollama vs. vLLM, and why we built directly without LangChain. |
| **02** | [chapter_02_pdf_preprocessing_ocr_and_tables.md](chapter_02_pdf_preprocessing_ocr_and_tables.md) | Why `pdfplumber` hit a `75%` ceiling on scans, selective OCR (`PyMuPDF + Docling + Tesseract`), and financial data cleaning rules. |
| **03** | [chapter_03_chunking_and_contextual_metadata.md](chapter_03_chunking_and_contextual_metadata.md) | How `recursive_500t`, contextual headers, and header-repeating tables boosted `R@1` (`0.45 → 0.65`) and multi-company accuracy (`Co@1`). |
| **04** | [chapter_04_embeddings_tokenization_and_hybrid_search.md](chapter_04_embeddings_tokenization_and_hybrid_search.md) | Dense (`BGE-M3`) vs. Keyword (`BM25/FTS`), exact financial tokens (`4,200`, `(1,240)`, `10-K`, `FY2024`), RRF, and Phase 2 Khmer readiness. |
| **05** | [chapter_05_reranking_and_two_gate_grounding.md](chapter_05_reranking_and_two_gate_grounding.md) | Cross-encoder reranking (`bge-reranker-v2-m3`), the double-sigmoid bug, `MIN_RELEVANCE_SCORE`, two-gate `NOT_COVERED` refusal, and metadata-only citations. |
| **06** | [chapter_06_visual_rag_and_colqwen_tradeoffs.md](chapter_06_visual_rag_and_colqwen_tradeoffs.md) | `ColPali` / `ColQwen2` vs. Hybrid Text RAG (`6.03 MB` vs. `83.02 MB`), why `768 px` full-page VLM failed, and selective high-res cropping. |
| **07** | [chapter_07_database_sql_rbac_and_async_workers.md](chapter_07_database_sql_rbac_and_async_workers.md) | One PostgreSQL 17 + `pgvector` DB, SQL-enforced RBAC & collections, deletion cascades, and why ingestion runs in RQ + Redis workers. |
| **08** | [chapter_08_local_hardware_profiling_and_benchmarking.md](chapter_08_local_hardware_profiling_and_benchmarking.md) | CPU vs. GPU reality (`76 min` vs. `4.5 min`), `max_length=512` rerank speedup, 1-variable ablations, and Oracle failure attribution. |
