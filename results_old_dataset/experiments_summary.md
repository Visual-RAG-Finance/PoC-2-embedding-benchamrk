# Modular RAG Experiment Leaderboard

| Experiment | Chunker | Embedder | Store | Retriever | Reranker | Chunks | R@1 | R@5 | R@20 | MRR@10 | Co@1 | Avg ms | Peak RAM (GB) |
| :--- | :--- | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fixed_v1__ollama_bge_m3__numpy__hybrid_rrf__none` | `fixed_v1` | `ollama_bge_m3` | `numpy` | `hybrid_rrf` | `none` | 3960 | 0.45 | 0.70 | 0.95 | 0.58 | 0.90 | 2384.0 | 0.34 |
| `recursive_500t__ollama_bge_m3__numpy__hybrid_rrf__none` | `recursive_500t` | `ollama_bge_m3` | `numpy` | `hybrid_rrf` | `none` | 2161 | 0.65 | 0.80 | 0.95 | 0.72 | 0.95 | 2150.4 | 0.23 |
| `fixed_v1__st_bge_small__numpy__hybrid_rrf__none` | `fixed_v1` | `st_bge_small` | `numpy` | `hybrid_rrf` | `none` | 3960 | 0.50 | 0.75 | 0.95 | 0.63 | 0.85 | 20.1 | 0.81 |
| `fixed_v1__ollama_bge_m3__sqlite__hybrid_rrf__none` | `fixed_v1` | `ollama_bge_m3` | `sqlite` | `hybrid_rrf` | `none` | 3960 | 0.55 | 0.75 | 0.90 | 0.63 | 0.95 | 2385.9 | 0.28 |
| `recursive_500t__ollama_bge_m3__sqlite__hybrid_rrf__none` | `recursive_500t` | `ollama_bge_m3` | `sqlite` | `hybrid_rrf` | `none` | 2161 | 0.65 | 0.75 | 0.90 | 0.72 | 1.00 | 2145.5 | 0.27 |
