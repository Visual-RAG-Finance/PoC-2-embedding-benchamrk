# Benchmark 2: Embedding Models

**Project:** Finance Visual Document RAG Assistant (Group 24)  
**Purpose:** Explain *what* an embedding model does, *which* local models we benchmark, *why* we test them on our own financial PDFs, and *how* we pick the winner.

---

## 1. What Is an Embedding Model?
An **embedding model** (a Bi-Encoder neural network) converts text into a fixed-length list of numbers (a vector) representing its **meaning**. Texts with similar meaning—like `"revenue"` and `"net sales"`—produce vectors that point in nearly the same direction (measured by **cosine similarity**).

In RAG, the embedding model sets the **ceiling on answer quality**: if it fails to retrieve the right financial page, the Answer LLM can never answer correctly.

---

## 2. Why We Benchmark Local Embedding Models
1. **Strict On-Premise Privacy:** Company financial PDFs must never leave the company network, ruling out cloud APIs (`text-embedding-3-*`, Cohere, Voyage).
2. **Public Leaderboards (MTEB) Don't Reflect Finance:** MTEB tests general Wikipedia/news text, not multi-company financial statements with long tables.
3. **Expensive to Change Later:** Switching embedding models later requires changing the `pgvector` column dimension (`vector(N)`) and **re-embedding every document**.
4. **Phase 2 Khmer Requirement:** By Capstone II, the system must answer English questions on Khmer PDFs and Khmer questions on English PDFs without re-indexing Phase 1 documents.

---

## 3. What We Benchmark (Competitors & Technology)

| Competitor | Backbone & Runtime | Dims | Max Tokens | Multilingual (Khmer)? | Size / License |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`BAAI/bge-m3` ★ *(Target)*** | XLM-RoBERTa (568M) · Ollama / `sentence-transformers` | 1,024 | **8,192** | **Yes (100+)** | ~2.3 GB · MIT |
| **`BAAI/bge-small-en-v1.5`** | BERT-small (33M) · `sentence-transformers` | 384 | 512 | No (English) | ~133 MB · MIT |
| **`all-MiniLM-L6-v2`** | MiniLM-L6 (22M) · `sentence-transformers` | 384 | **256** | No (English) | ~90 MB · Apache-2.0 |
| **`intfloat/multilingual-e5-base`** *(Optional)* | XLM-RoBERTa-base (278M) · `sentence-transformers` (`query:`/`passage:`) | 768 | 512 | **Yes (100+)** | ~1.1 GB · MIT |

### Definition & How Each Competitor Works
- **`BAAI/bge-m3` (Multilingual Multi-Granularity Dense Encoder):** A 568M-parameter XLM-RoBERTa encoder trained with contrastive learning across 100+ languages (including Khmer). Reads up to **8,192 tokens** in one pass and outputs a **1,024-dim** vector (via `[CLS]` pooling + L2 normalization)—so large financial tables never get silently truncated, and English + Khmer map into the same vector space.
- **`BAAI/bge-small-en-v1.5` (Compact English Retrieval Specialist):** A small 33M-parameter BERT encoder trained specifically for English retrieval. Outputs a **384-dim** vector with a **512-token** limit. Much faster and smaller (~133 MB) than `bge-m3`, but silently cuts off tables longer than 512 tokens and cannot handle Phase 2 Khmer.
- **`all-MiniLM-L6-v2` (Lightweight Generalist Baseline):** A tiny 22M-parameter 6-layer MiniLM encoder trained for general English sentence similarity (mean pooling → **384-dim** vector). Extremely fast on CPU (~90 MB), but truncates silently at **256 tokens**—making it a great baseline to demonstrate why lightweight general models struggle on dense financial reports.
- **`intfloat/multilingual-e5-base` (Multilingual Prefix-Based Rival):** A 278M-parameter XLM-RoBERTa encoder outputting **768-dim** vectors (512-token limit) across 100+ languages. Uses explicit asymmetric prefixes—`"query: "` for user questions and `"passage: "` for document chunks—to separate short queries from long passages.

---

## 4. Controlled Test Setup & Metrics
- **Held Fixed:** Chunker = `recursive_500t`, Store = `numpy` (L2-normalized exact cosine), Retriever = standalone `dense`, Reranker = `none`, frozen query set.
- **Metrics Evaluated:**
  - **Accuracy:** `Recall@1`, `Recall@5`, `Recall@20`, `MRR@10`, `Co@1` (especially on **Synonyms** and **Long Table** queries where 256/512-token models silently truncate!).
  - **Index-Time Hardware Cost (isolated process):** Peak RAM (`psutil`), Peak VRAM (`torch.cuda`), throughput (`chunks/sec`), and vector storage footprint (`N × dim × 4 bytes`).
  - **Query Latency:** Avg & P95 ms per query embedding.

---

## 5. Expected Outcome & Decision
- **`all-MiniLM-L6-v2`** (256-token limit) will be fastest but drop sharply on long financial tables and complex synonyms.
- **`BAAI/bge-small-en-v1.5`** will be fast on English prose, but lacks Khmer support and truncates tables >512 tokens.
- **`BAAI/bge-m3`** is expected to win on overall `Recall@20` / `Recall@5` while uniquely satisfying **8,192-token table support + Phase 2 Khmer cross-lingual retrieval** (~2.32 GB peak RAM on CPU, ~205 MB raw vector storage per 50,000 chunks).
