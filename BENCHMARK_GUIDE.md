# PoC Embedding & Retrieval Benchmark Guide

This guide explains how to run the standalone **BGE-M3 dense** vs. **BM25 keyword** (+ optional **Hybrid RRF**) benchmark over your 6-company annual report corpus (`3,960` chunks in `data/chunks.json` and `data/embeddings.npy`).

## 1. Files Added (Zero Extra Packages Needed)

| File | Purpose |
| :--- | :--- |
| `data/test_queries.json` | 20 verified ground-truth financial queries across NVIDIA, Alphabet, Amazon, Apple, Microsoft, and Walmart (split into `exact_number`, `exact_code`, `synonym`, and `multi_company`). |
| `src/benchmark.py` | Self-contained benchmark runner using only `numpy`, `requests`, and Python stdlib (no extra `pip install` needed). Saves JSON outputs to `results/`. |

## 2. How to Run

Activate your `.venv` inside `poc-embedding-models/`:

```powershell
cd E:\Gen11-Y3-Capstone\VisualDocumentRAGAssistant\poc-embedding-models
.\.venv\Scripts\Activate.ps1
```

### Step A — Inspect Financial Tokenization Edge Cases (No Ollama Needed)
```powershell
python src/benchmark.py --inspect-tokens
```
Shows how standard vs. financial-aware tokenizers split `4,200`, `(1,240)`, `(4,890)`, `10-K`, `FY2024`, and `non-GAAP`, and counts literal occurrences in `chunks.json`.

### Step B — Run Standalone BGE-M3 Dense (Requires Ollama Running with `bge-m3:latest`)
```powershell
python src/benchmark.py --mode bge-m3
```

### Step C — Run Standalone BM25 (Compare Standard vs. Financial Tokenizer)
```powershell
python src/benchmark.py --mode bm25 --tokenizer standard
python src/benchmark.py --mode bm25 --tokenizer financial
```

### Step D — Run All Together (BGE-M3 vs. BM25 vs. Hybrid RRF)
```powershell
python src/benchmark.py --mode all --tokenizer standard
python src/benchmark.py --mode all --tokenizer financial
```

## 3. Metrics Reported

- **Hit@5**: % of queries where the expected `(document, page)` appears in Top 5 (what goes to the Answer LLM).
- **Hit@20**: % of queries where the expected `(document, page)` appears in Top 20 (what goes to the Reranker).
- **MRR**: Mean Reciprocal Rank (`1 / rank` of the first correct page; `1.00` = always #1).
- **Zero%**: % of queries returning 0 results (highlights strict keyword/tokenizer failures).
- **Co@1**: % of queries where the #1 retrieved chunk comes from the **right company** (reveals cross-company bleed when company names aren't in chunk text).
- **Avg ms / P95 ms**: Query latency in milliseconds.

## 4. Optional: PostgreSQL FTS Tokenization Check

If your Docker PostgreSQL instance is running, run this SQL query to compare PostgreSQL's `english` FTS parser directly against the Python tokenizers above:

```sql
SELECT alias, description, token, lexemes
FROM ts_debug('english', '4,200 (1,240) (4,890) 10-K FY2024 non-GAAP');
```
