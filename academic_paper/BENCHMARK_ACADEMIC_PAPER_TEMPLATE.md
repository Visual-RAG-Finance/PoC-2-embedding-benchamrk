# [Paper Title: Empirical Benchmarking of Local Hybrid Retrieval and Embedding Architectures for Financial Document RAG]

> **Data Integrity Policy (Authoritative Rule):**  
> This document is a **strictly verified academic paper template**. Every numerical result, hardware measurement, latency figure, memory footprint, dataset count, and error count **must** be populated exclusively from executed benchmark scripts and persisted output files in this repository (e.g., `results/*.json`, `results/*.csv`). **No estimated, interpolated, or unverified values are permitted.** Any section whose experiment has not yet been executed must remain marked `[TBD — Pending Execution]`.

---

## Manuscript Metadata

| Field | Value |
| :--- | :--- |
| **Title** | `[TBD — Final Paper Title]` |
| **Authors** | `[TBD — Author Names & Student IDs]` |
| **Affiliation** | `[TBD — Department, University / Capstone Group]` |
| **Advisor** | `[TBD — Advisor Name]` |
| **Course / Track** | `[TBD — Capstone / Research Track]` |
| **Date** | `[TBD — Submission Date]` |
| **Repository Commit / Tag** | `[TBD — git rev-parse --short HEAD]` |

---

## Abstract

`[TBD — 150–250 words structured as: (1) Context & Problem Statement, (2) Objective & Research Questions, (3) Experimental Methodology & Corpus Summary, (4) Key Verified Quantitative Findings with exact metrics, and (5) Primary Conclusion & Practical Implications.]`

**Keywords:** Retrieval-Augmented Generation (RAG), Dense Embeddings, Hybrid Retrieval, BM25, Reciprocal Rank Fusion (RRF), Cross-Encoder Reranking, Financial Document Understanding, Local / On-Premise Benchmarking.

---

## 1. Introduction

### 1.1 Background & Motivation
`[TBD — Explain why local/on-premise retrieval for complex financial documents (tables, charts, multi-page annual reports, scanned pages, numeric precision) is challenging and why empirical component-level benchmarking is required before production deployment.]`

### 1.2 Problem Statement
`[TBD — Define the exact engineering and research problem being investigated, including privacy/on-premise constraints, hardware boundaries, and failure modes in financial retrieval.]`

### 1.3 Research Questions (RQs)
- **RQ1 (Chunking):** How do document segmentation strategies affect retrieval accuracy and index footprint on financial documents?
- **RQ2 (Embedding Models):** What are the accuracy, latency, and resource trade-offs among candidate local embedding models?
- **RQ3 (Search & Fusion Strategies):** How do standalone lexical search (BM25 / FTS), standalone dense vector search, and Hybrid Reciprocal Rank Fusion (RRF) compare across financial query categories?
- **RQ4 (Reranking & Abstention Gating):** To what extent does second-stage cross-encoder reranking improve ranking precision, and how effectively does a relevance score threshold reject out-of-scope (OOS) queries?
- **RQ5 (Storage Backends & Hardware Feasibility):** How do candidate vector/keyword storage engines compare in latency, disk footprint, and memory usage under local hardware constraints?

### 1.4 Contributions & Scope
- `[TBD — Bullet list of verified empirical contributions.]`
- **Explicit Scope Boundaries:** `[TBD — Document what is out of scope in this benchmark (e.g., RBAC/auth, cloud APIs, fine-tuning, etc.) and reference design docs where deferred.]`

---

## 2. Background & Related Work

### 2.1 Dense vs. Lexical Retrieval in Domain-Specific RAG
`[TBD — Cite foundational literature on BM25, dense passage retrieval, and hybrid retrieval in specialized/financial domains.]`

### 2.2 Reciprocal Rank Fusion (RRF) and Two-Stage Reranking
`[TBD — Cite Cormack et al. (2009) for RRF and cross-encoder reranking literature; explain recall-vs-precision trade-offs between bi-encoders and cross-encoders.]`

### 2.3 Financial Document Retrieval Challenges
`[TBD — Discuss numeric/accounting tokenization (e.g., parenthesized negatives, comma-separated figures, fiscal identifiers), multi-column tables, visual charts, and scanned/OCR-dependent PDFs.]`

---

## 3. Experimental Methodology

### 3.1 Controlled Variable (One-Factor-at-a-Time) Design
To isolate the causal effect of each pipeline component, all experiments follow a controlled ablation protocol: **only one stage is varied at a time while all upstream/downstream stages, corpus inputs, and query sets remain frozen.**

```mermaid
flowchart LR
    DATA["Frozen Corpus & Query Set"] --> S1["Stage 1: Extraction / Preprocessing"]
    S1 --> S2["Stage 2: Chunking"]
    S2 --> S3["Stage 3: Embedding Model"]
    S3 --> S4["Stage 4: Vector & Keyword Store"]
    S4 --> S5["Stage 5: Retrieval & Fusion"]
    S5 --> S6["Stage 6: Reranking & OOS Gate"]
    S6 --> EVAL["Deterministic Evaluator & Profiler"]
```

### 3.2 Benchmark Corpus
*Source Verification:* `[TBD — Script/file verifying exact document counts, page counts, and extracted text statistics]`

| Document ID | Source File | Document Type | Total Pages | Digital Text Pages | Scanned / Zero-Text Pages | Extracted Chunks |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| `DOC-01` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Total** | **`[TBD]` PDFs** | — | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** | **`[TBD]`** |

### 3.3 Evaluation Query Set
*Source Verification:* `[TBD — e.g., data/test_queries.json]`

| Query Category | Query IDs | Count ($n$) | Ground-Truth Definition | Purpose / What It Tests |
| :--- | :---: | :---: | :--- | :--- |
| `[TBD — e.g., digital_prose]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `[TBD — e.g., complex_table]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `[TBD — e.g., visual_chart]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `[TBD — e.g., scanned_page]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `[TBD — e.g., calculation]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `[TBD — e.g., out_of_scope]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| **Total** | — | **`[TBD]`** | — | — |

### 3.4 Hardware & Software Environment
*Source Verification:* `[TBD — Verified directly from benchmark JSON hardware block & Python environment freeze]`

| Component | Verified Specification |
| :--- | :--- |
| **CPU** | `[TBD]` |
| **Logical / Physical Cores** | `[TBD]` |
| **System RAM** | `[TBD]` |
| **GPU / VRAM** | `[TBD]` |
| **Operating System** | `[TBD]` |
| **Python / Runtime Versions** | `[TBD]` |
| **Inference Backends** | `[TBD — e.g., Ollama version, PyTorch, sentence-transformers]` |
| **Storage Engines** | `[TBD — e.g., SQLite / sqlite-vec / FTS5 / pgvector versions]` |

### 3.5 Pipeline Configurations Evaluated
*Source Verification:* `[TBD — Reference exact module paths in pipeline/ and CLI parameters]`

- **Extraction:** `[TBD]`
- **Chunking Variants:** `[TBD]`
- **Embedding Models:** `[TBD]`
- **Retrieval / Fusion Methods:** `[TBD]`
- **Reranker Models & Truncation Limits:** `[TBD]`
- **Vector / Keyword Stores:** `[TBD]`

---

## 4. Evaluation Metrics & Profiling Protocol

### 4.1 Retrieval Quality Metrics
For a set of answerable queries $Q$ with $|Q| = N$, let $\text{rank}(q)$ denote the 1-based rank of the first relevant ground-truth page/chunk retrieved for query $q$:

- **Hit@k / Recall@k:**
  $$\text{Hit@}k = \frac{1}{N} \sum_{q \in Q} \mathbb{I}\!\left(\text{rank}(q) \le k\right)$$
- **Mean Reciprocal Rank (MRR@k):**
  $$\text{MRR@}k = \frac{1}{N} \sum_{q \in Q} \begin{cases} \frac{1}{\text{rank}(q)} & \text{if } \text{rank}(q) \le k \\ 0 & \text{otherwise} \end{cases}$$
- **Top-1 Document / Entity Accuracy ($\text{Co@1}$):** Fraction of answerable queries where the rank-1 retrieved unit originates from the correct target document/organization.
- **Zero-Result Rate ($\text{Zero\%}$):** Fraction of queries returning zero matching candidates (relevant for strict lexical/FTS queries).
- **Out-of-Scope (OOS) Refusal Rate & False Refusal Rate:** Evaluated on unanswerable queries ($Q_{\text{OOS}}$) vs. answerable queries ($Q_{\text{ans}}$) under a relevance score threshold $\tau$.

### 4.2 Reciprocal Rank Fusion (RRF) Formulation
$$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60$$

### 4.3 Systems & Efficiency Metrics
- **Indexing Latency (s) & Throughput (chunks/s)**
- **Query Latency (ms):** Mean and 95th percentile (P95), explicitly distinguishing cached vs. uncached query embedding paths.
- **Storage Footprint (MB):** Persisted index size on disk.
- **Peak Memory Usage (GB):** Peak process RAM and GPU VRAM profiled separately for offline indexing and online querying/reranking.

---

## 5. Experimental Results

> **Verification Reminder:** Every table below must cite its exact raw result file path (e.g., `results/<experiment>.json`). Do not merge incompatible runs (e.g., different corpora or different query sets) into the same comparison table without explicit labeling.

### 5.1 Experiment 1: Chunking Strategy Benchmark
*Result File:* `[TBD — Pending Execution / Path to JSON]`  
*Fixed Variables:* `[TBD]`

| Chunking Strategy | Total Chunks | Chunking Time (s) | Hit@1 | Hit@5 | Hit@20 | MRR@10 | Avg Query Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

*Key Observations:* `[TBD — Strictly derived from the table above.]`

---

### 5.2 Experiment 2: Embedding Model Benchmark
*Result File:* `[TBD — Pending Execution / Path to JSON]`  
*Fixed Variables:* `[TBD]`

| Embedding Model | Dim | Index Time (s) | Throughput (chunks/s) | Peak RAM / VRAM (GB) | Disk (MB) | Hit@1 | Hit@5 | MRR@10 | Avg Query (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

*Key Observations:* `[TBD]`

---

### 5.3 Experiment 3: Retrieval & Fusion Strategy Benchmark
*Result File:* `[TBD — e.g., results/story2_comparison_results.json]`  
*Fixed Variables:* `[TBD]`

| Retrieval Strategy | Hit@1 | Hit@5 | Hit@20 | MRR@10 | Co@1 | Zero% | Avg Latency (ms) | P95 Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `[TBD — Dense]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `[TBD — BM25 Standard]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `[TBD — BM25 Financial]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `[TBD — Hybrid RRF]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `[TBD — Hybrid + Reranker]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

#### 5.3.1 Per-Category Breakdown
*Result File:* `[TBD]`

| Query Category | $n$ | Hit@1 | Hit@5 | Hit@20 | MRR@10 | Notable Failure Cases |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

---

### 5.4 Experiment 4: Reranking & Out-of-Scope (OOS) Confidence Gating
*Result File:* `[TBD]`  
*Fixed Variables:* `[TBD]`

| Reranker / Threshold ($\tau$) | Hit@1 | Hit@5 | MRR@10 | OOS Refusal Rate | False Refusal Rate | Peak RAM / VRAM (GB) | Avg Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

---

### 5.5 Experiment 5: Vector & Keyword Storage Backend Benchmark
*Result File:* `[TBD]`  
*Fixed Variables:* `[TBD]`

| Storage Backend | Index Build Time (s) | Disk Footprint (MB) | Peak RAM (GB) | Hit@5 | Avg Query Latency (ms) | P95 Query Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

---

### 5.6 Financial Tokenization / Domain Edge-Case Ablation (Optional / If Run)
*Result File:* `[TBD]`

| Edge-Case Pattern | Standard Tokenizer Outcome | Financial Tokenizer Outcome | Verified Query / Evidence |
| :--- | :--- | :--- | :--- |
| `[TBD]` | `[TBD]` | `[TBD]` | `[TBD]` |

---

## 6. Error Analysis & Discussion

### 6.1 Systematic Failure Taxonomy
*Source Verification:* `[TBD — e.g., results/story2_per_query.csv]`

| Failure Type | Affected Query IDs | Root Cause (Verified) | Architectural Mitigation |
| :--- | :---: | :--- | :--- |
| `[TBD — e.g., Missing OCR / Zero Digital Text]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `[TBD — e.g., Reranker Rank Demotion]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `[TBD — e.g., Same-Entity Temporal Trap (OOS)]` | `[TBD]` | `[TBD]` | `[TBD]` |

### 6.2 Answering the Research Questions
- **RQ1:** `[TBD — Evidence-backed answer citing Section 5.1]`
- **RQ2:** `[TBD — Evidence-backed answer citing Section 5.2]`
- **RQ3:** `[TBD — Evidence-backed answer citing Section 5.3]`
- **RQ4:** `[TBD — Evidence-backed answer citing Section 5.4]`
- **RQ5:** `[TBD — Evidence-backed answer citing Section 5.5]`

### 6.3 System Trade-Offs (Accuracy vs. Latency vs. Memory)
`[TBD — Synthesize verified Pareto trade-offs across CPU-only vs. GPU deployment targets.]`

---

## 7. Threats to Validity & Limitations

- **Internal Validity:** `[TBD — e.g., query caching behavior during latency timing, extractor limitations such as pdfplumber lacking OCR, truncation effects at max_length=512.]`
- **External Validity:** `[TBD — e.g., corpus size, number of evaluation queries, domain specificity to financial reports.]`
- **Construct Validity:** `[TBD — e.g., page-level vs. chunk-level ground-truth matching, retrieval recall vs. downstream LLM answer faithfulness.]`

---

## 8. Conclusion & Production Recommendations

### 8.1 Summary of Findings
`[TBD — Concise synthesis of verified findings only.]`

### 8.2 Recommended Production Architecture
`[TBD — Concrete stack recommendations justified strictly by Section 5 & Section 6 results.]`

### 8.3 Future Work
`[TBD — e.g., OCR-integrated pipeline re-benchmarking, GPU fp16 latency profiling, end-to-end LLM generation faithfulness evaluation, RBAC-scoped retrieval.]`

---

## 9. Reproducibility & Artifact Provenance

To ensure full auditability for academic review, every table and figure in this paper maps to a reproducible command and persisted output file:

| Paper Section / Table | Execution Command | Raw Output File | Git Commit |
| :--- | :--- | :--- | :---: |
| `[TBD — e.g., Table 5.1]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `[TBD — e.g., Table 5.2]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `[TBD — e.g., Table 5.3]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `[TBD — e.g., Table 5.4]` | `[TBD]` | `[TBD]` | `[TBD]` |
| `[TBD — e.g., Table 5.5]` | `[TBD]` | `[TBD]` | `[TBD]` |

---

## References

`[TBD — Add verified peer-reviewed citations in IEEE or APA format, e.g., Robertson & Zaragoza (2009) BM25; Cormack et al. (2009) RRF; Chen et al. (2024) BGE-M3; Lewis et al. (2020) RAG; etc.]`

---

## Appendix A: Per-Query Evaluation Log
*Source File:* `[TBD — Link to persisted CSV/JSON per-query breakdown]`

`[TBD — Summary or full per-query table exported directly from evaluation script.]`
