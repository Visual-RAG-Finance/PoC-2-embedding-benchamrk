# Benchmark 1: Chunking Strategies

**Project:** Finance Visual Document RAG Assistant (Group 24)  
**Purpose:** Explain *what* chunking is, *what* strategies we benchmark, *why* it matters for financial PDFs, and *how* we evaluate the winner.

---

## 1. What Is Chunking?
Annual reports (Form 10-K) are 100–150+ pages long—far too large to embed as one vector or fit into a local LLM's 4,096-token context window. **Chunking** splits each PDF into smaller, self-contained pieces ("chunks") before indexing.

Every chunk carries metadata (`company`, `document`, `page`, `content_type`) so our backend can build verifiable document + page citations.

---

## 2. Why We Benchmark Chunking (Finance-Specific Risks)
Industry studies show **~80% of RAG failures trace back to ingestion and chunking**, not the LLM. In our 6-company financial corpus, naive chunking caused three concrete problems:
1. **Missing company identity on tables:** A financial table on page 40 rarely repeats `"NVIDIA"` or `"Walmart"` inside its cells, causing cross-company confusion across 6 annual reports.
2. **Oversized tables (`4,000+` chars):** Keeping giant multi-page tables in one chunk caused CPU reranking to spike to **48.4 s/query** due to $O(L^2)$ attention scaling.
3. **Tiny junk tables (`23–43` chars):** Layout borders misdetected as tables add noise to search results.

---

## 3. What We Benchmark (Competitors & Technology)

| Competitor | Method & Technology | Key Settings |
| :--- | :--- | :--- |
| **`fixed_v1`** *(Baseline)* | Sliding character window (`src/chunking.py`, Python `re`) | `1,000` chars (~220 tokens), `150` overlap, no header, raw whole tables |
| **`recursive_500t` ★ *(Target)*** | Priority recursive split (`\n\n` → `\n` → `. ` → ` `) + contextual header `[Company \| Doc \| Page \| Type]` + junk-table filter (`< 60` chars) + row-split oversized tables (`> 2,400` chars) repeating Markdown headers | `~500` tokens (`~2,000` chars), `15%` overlap (`300` chars) — matches [TECH_STACK.md](../../docs/TECH_STACK.md) |
| **`semantic`** *(Embedding-Based)* | Sentence-similarity semantic splitter (`sentence-transformers` cosine similarity between adjacent sentences) | Splits when cosine similarity between consecutive sentences drops below a threshold (e.g., 95th-percentile distance or `< 0.72`); tables kept structured |
| **`page_level`** *(Simple Baseline)* | 1 full page = 1 chunk (page text + tables concatenated) | No sub-page splitting |

### Definition & How Each Competitor Works
- **`fixed_v1` (Fixed-Size Sliding Window):** Cuts text strictly by character count (`1,000` chars) with a `150`-char overlap, backing up to the nearest newline or space. Simple and fast, but ignores section structure, omits the company name on tables, and keeps giant 4,000-char tables intact.
- **`recursive_500t` (Recursive Structure-Aware + Contextual Headers):** Tries to split text on the largest natural boundary first—paragraphs (`\n\n`), then lines (`\n`), then sentences (`. `), then words (` `)—so ideas stay together inside ~500-token chunks with 15% overlap. Prepends `[Company | Document | Page | Type]` to every chunk, removes `< 60`-char junk tables, and splits oversized tables by row while repeating the Markdown column header on each piece.
- **`semantic` (Sentence-Similarity Semantic Chunking):** Splits each page into sentences, embeds every sentence with an embedding model, and computes cosine similarity between sentence $i$ and sentence $i+1$. Whenever similarity drops sharply (indicating a topic shift), it starts a new chunk. Keeps topic boundaries clean, but requires extra embedding calls during ingestion and can produce very short fragments if tuned too aggressively (so we benchmark it empirically against `recursive_500t`!).
- **`page_level` (Full-Page Chunking):** Treats each PDF page as a single chunk (combining its text and tables). Zero splitting logic and maps 1-to-1 to page citations, but dense 10-K pages mixing multiple topics can dilute the embedding vector and inflate LLM prompt size.

---

## 4. Controlled Test Setup & Metrics
- **Held Fixed:** Embedder = `BAAI/bge-m3`, Store = `numpy`, Retriever = `hybrid_rrf`, Reranker = `none`, frozen query set (`data/test_queries.json`).
- **Metrics Evaluated:**
  - **Retrieval accuracy:** `Recall@5`, `Recall@20`, `MRR@10`
  - **Cross-company accuracy:** `Co@1` (% of queries where Rank #1 is from the right company — tests the contextual header!)
  - **Corpus efficiency:** Total chunk count, max chunk size, embedding time, and downstream rerank latency.

---

## 5. Expected Outcome & Decision
We expect **`recursive_500t`** to:
- Cut total chunks roughly in half (`~3,960 → ~2,000`), speeding up indexing by ~2×.
- Raise **`Co@1`** and **`Recall@5`** by injecting `[Company | Doc | Page | Type]` into every chunk.
- Eliminate the 48.4 s CPU rerank latency spike by capping oversized tables while preserving Markdown headers.
