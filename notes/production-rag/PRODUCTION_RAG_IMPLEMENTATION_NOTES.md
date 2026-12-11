# Production RAG: Implementation & Optimization — Reference Notes & Mapping to Group 24

**Source Article:** *Production RAG: Real-World Implementation & Optimization* by Jay Thakkar (Programming Partner, June 19, 2026)  
**Purpose:** Structured Markdown study & implementation reference for Group 24's Finance Visual Document RAG Assistant.

---

## 1. End-to-End 6-Stage Production RAG Pipeline

```mermaid
flowchart LR
    A[1. Data Ingestion<br/>PDF / MD / HTML / API] --> B[2. Semantic Chunking<br/>& Embedding]
    B --> C[3. Vector Indexing<br/>HNSW / IVF_FLAT]
    C --> D[4. Hybrid Retrieval<br/>Vector + BM25]
    D --> E[5. Cross-Encoder<br/>Reranking]
    E --> F[6. Grounded LLM<br/>Generation]
```

### Six Core Production Requirements
1. **Scalability:** Handle concurrent queries and growing corpora without latency spikes.
2. **Performance:** Interactive retrieval + generation times.
3. **Reliability:** Fault-tolerant components that degrade gracefully.
4. **Data Freshness:** Incremental ingestion / CDC so knowledge stays current.
5. **Cost-Effectiveness:** Optimize embedding, storage, and LLM inference costs.
6. **Evaluation:** Continuous automated metrics to catch regressions.

---

## 2. Data Preparation & Vector Indexing

### Chunking Strategies (Avoiding Context Loss, Overstuffing & Understuffing)
| Strategy | How It Works | Best For |
| :--- | :--- | :--- |
| **Fixed-Size + Overlap** | Split by fixed length with overlapping windows | Simple uniform prose (baseline) |
| **Recursive Character Splitting** | Splits on `["\n\n", "\n", " ", ""]` in priority order | Keeping paragraphs and sentences intact |
| **Document-Aware Splitting** | Splits along headings, sections, tables, bullet lists | Structured reports, PDFs, Markdown |
| **Embedding-Based Semantic Chunking** | Splits where cosine similarity between adjacent sentences drops | Long narrative documents with shifting topics |

### Vector Indexing Algorithms
- **HNSW (Hierarchical Navigable Small Worlds):** Multi-layer graph for fast Approximate Nearest Neighbor (ANN) search. Tune `M`, `ef_construction` (index time), and `ef_search` (query time).
- **IVF_FLAT (Inverted File Index):** Partitions vectors into clusters and searches only the closest clusters.

---

## 3. Retrieval, Reranking & Grounded Generation

### Hybrid Search (Solving the Lexical Gap)
- Combines **Semantic (Vector) Search** (meaning/synonyms, e.g., `"car repair"` ↔ `"automobile maintenance"`) with **Lexical (BM25 / Keyword) Search** (exact tickers/codes, e.g., `"AAPL"`, `"10-K"`, `"(4,890)"`).
- *Important Upgrade Note:* The article's tutorial snippet combines results via simple dictionary deduplication; in production, use **Reciprocal Rank Fusion (RRF, `k=60`)** to preserve ranking signals from both engines.

### Cross-Encoder Reranking
- Re-scores the initial candidate shortlist by reading `[query, chunk]` together as one pair, pushing the most directly relevant chunks to the top and cutting noise before LLM generation.

### Prompt Engineering Best Practices for RAG
1. **Clear Grounding Rules:** Explicitly instruct the LLM to answer *only* from the provided context and refuse if the answer isn't present.
2. **Delimited Context:** Wrap retrieved chunks in `<context>...</context>` tags before the question.
3. **Deterministic Generation:** Set `temperature = 0.0` for factual QA.
4. **Conversational History:** Summarize or select only relevant prior turns to avoid blowing the context window.

---

## 4. RAG Evaluation Metrics & Frameworks

| Layer | Metric | What It Measures |
| :--- | :--- | :--- |
| **Retrieval** | **Context Recall** | Are all pieces of evidence needed to answer present in retrieved chunks? |
| **Retrieval** | **Context Precision** | How much of the retrieved context is actually relevant (low noise)? |
| **Generation** | **Faithfulness (Factuality)** | Is every claim in the answer strictly supported by the retrieved context? |
| **Generation** | **Answer Relevancy** | Does the answer directly address the user's question? |
| **Generation** | **Answer Correctness** | Does the answer match the verified ground-truth answer? |

- **Automated Frameworks (LLM-as-a-Judge):** **Ragas**, **DeepEval**, and **LangChain Evaluation** automate faithfulness, relevancy, recall, and precision checks in CI/CD. *(Note: default Ragas calls OpenAI unless configured with a local LLM judge.)*

---

## 5. Optimization & Component Trade-Offs

### Performance & Cost Levers
- **Caching:** Cache frequent query embeddings and identical/near-identical LLM responses.
- **Async & Batching:** Run ingestion asynchronously in background workers; batch embedding calls.
- **Model Optimization:** Quantization (`float32 → int8 / fp16`), distillation, and smaller specialized models for sub-tasks.
- **Index Tuning & Observability:** Tune HNSW `ef_search`; log per-stage latency, throughput, error rates, queries, retrieved contexts, and generated responses.

### Component Trade-Off Summary
| Component | Options | Trade-Off Summary |
| :--- | :--- | :--- |
| **Vector DB** | Pinecone, Weaviate, Qdrant, Chroma | Managed cloud (Pinecone) vs. open-source/hybrid (Weaviate/Qdrant) vs. lightweight local prototype (Chroma). |
| **Embeddings** | OpenAI API, Cohere API, Sentence Transformers (local) | Paid APIs have privacy/cost trade-offs; local Sentence Transformers are free, private, and offline. |
| **Reranker** | Cohere Rerank (API), Open-source Cross-Encoders | Commercial APIs offer turnkey quality with external data transfer; local Cross-Encoders stay on-premise. |

---

## 6. Common Pitfalls & Future Trends

### Pitfalls to Avoid
- **Context Stuffing / Lost in the Middle** → Fix with aggressive reranking + tuned `top_k`.
- **Hallucinations Despite RAG** → Fix with strict prompts, faithfulness checks, and refusal gates.
- **Slow Retrieval** → Fix with HNSW tuning, caching, and efficient encoders.
- **Data Staleness & Embedding Drift** → Fix with incremental ingestion + periodic re-evaluation.
- **Sensitive Data Exposure** → Fix with **RBAC** inside retrieval + encryption at rest/in transit.

### Advanced / Future RAG Trends
- **Adaptive RAG:** Dynamically decides *whether* and *how* to retrieve based on query complexity.
- **Multi-Modal RAG:** Retrieves and reasons over **images, charts, tables**, audio, or video alongside text.
- **Self-Correcting RAG:** Re-queries or reformulates when confidence/faithfulness is low.
- **Agentic RAG:** Plans multi-step retrieval + tool calls (e.g., calculators).
- **Graph RAG:** Traverses knowledge graphs for multi-hop entity relationships.

---

## 7. Direct Mapping & Key Differences vs. Group 24's System

| Area | Article Tutorial Choice | Group 24 Choice ([TECH_STACK.md](../docs/TECH_STACK.md)) | Why Group 24 Chose Differently |
| :--- | :--- | :--- | :--- |
| **Orchestration** | LangChain (`RecursiveCharacterTextSplitter`, `BM25Retriever`) | **Direct Python libraries** (no LangChain) | Keeps SQL RBAC, page/bbox citations, and visual VLM routing explicit and easy to defend. |
| **Vector Store** | ChromaDB (`all-MiniLM-L6-v2`) | **PostgreSQL 17 + `pgvector` (HNSW)** + **`BAAI/bge-m3`** | One database for vectors, FTS, users, RBAC grants, collections, and cascading deletes; 8,192-token window + Khmer-ready. |
| **Hybrid Merge** | Simple dict deduplication | **Reciprocal Rank Fusion (`k = 60`)** | Preserves consensus ranking from both dense and lexical branches. |
| **Reranker** | `ms-marco-MiniLM-L-6-v2` (English-only) | **`BAAI/bge-reranker-v2-m3`** (multilingual) | Lifted `Recall@5` from `0.70 → 0.85` on our financial corpus and supports Phase 2 Khmer. |
| **Generation LLM** | OpenAI `gpt-3.5-turbo` (cloud) | **Local `Qwen3 4B/8B` + `Qwen2.5-VL`** (Ollama / vLLM) | 100% on-premise—zero company financial data leaves the network; supports **Multi-Modal RAG** for charts/tables. |
| **Evaluation** | Ragas (OpenAI judge) | **Custom scripts (`evaluation/`)** + verified Finance QA set | Deterministic, offline, measures `Recall@5`, `MRR`, numerical/calculation accuracy, citation accuracy, and `NOT_COVERED` gating. |
