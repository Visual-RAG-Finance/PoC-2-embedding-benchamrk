# Chapter 4 — Embeddings, Financial Tokenization & Hybrid Search

## 1. Dense vs. Keyword Search: Neither Wins Alone
Running standalone **BGE-M3 dense search** vs. standalone **BM25/FTS keyword search** across our multi-company corpus proved why financial RAG must be **hybrid**:

| Query Pattern | Dense (`BGE-M3`) | Keyword (`BM25 / FTS`) |
| :--- | :--- | :--- |
| **Financial synonyms** (*revenue ↔ net sales*, *CapEx ↔ equipment*) | **Strong** — understands meaning | **Weak** — often `0` hits when words differ |
| **Exact numbers & codes** (`4,200`, `(1,240)`, `10-K`, `Note 12`) | **Noisy** — blurs similar numbers & adjacent years | **Very strong** (if tokenized cleanly) |
| **Speed on CPU** | `~2.26 s/query` (`ollama_bge_m3`) | **`2.4–3.0 ms/query`** |

## 2. Financial Tokenization Edge Cases (What Broke Standard BM25)
A standard regex tokenizer (`[a-z0-9]+`) silently breaks financial text:
- **`4,200`** → split into `['4', '200']` (matches generic `4` and `200` everywhere, destroying IDF).
- **`(4,890)` / `(1,240)`** → stripped of parentheses into `['4', '890']` (loses **negative/loss** meaning!).
- **`10-K` / `non-GAAP`** → split into `['10', 'k']` and `['non', 'gaap']`.

**Our ablation result:** Adding financial tokenization (`4200`, `neg_4890`, `10-k`) lifted `exact_number` `Recall@5` to **`100%` (`MRR 0.87`)**.

**Bonus negative lesson (what did NOT work):** Naively expanding `FY2024 → fiscal` **hurt** BM25 scores on date-headed tables (*"Year Ended Jan 28, 2024"*) due to term-frequency dilution. Leaving fiscal-period semantics to `BGE-M3` worked better.

## 3. Why Reciprocal Rank Fusion (`RRF, k=60`)
Dense cosine scores (`0.40–0.85`) and BM25 scores (`0.0–35.0`) live on completely different scales. **RRF** merges both Top-20 lists using only their **rank positions**:
$$\text{RRF}(d) = \frac{1}{k + \text{rank}_{\text{dense}}(d)} + \frac{1}{k + \text{rank}_{\text{keyword}}(d)} \quad (k = 60)$$
No fragile score normalization weights to hand-tune!

## 4. Why `BAAI/bge-m3` Even for Phase 1 (English)
Even though English-only `bge-small-en-v1.5` is ~30× faster on CPU and slightly stronger on pure English dev tests, we keep **`BAAI/bge-m3`** (1024-dim, 8,192 tokens, 100+ languages) as our production target so **Phase 2 (Khmer + cross-language English↔Khmer)** works without re-embedding the entire database. *(Bonus: BGE-M3 also supports sparse lexical weights, which helps when Postgres `english` FTS cannot segment Khmer!)*

## 5. Minimal Pre-Retrieval Lesson
We learned **not** to run LLM Multi-Query Expansion (3–4 queries) locally—it adds seconds of latency and `BGE-M3` already handles synonyms. Keep Pre-Retrieval lean: **SQL RBAC/collection scoping + deterministic financial tokenization + conditional follow-up rewriting on Turn 2+ only**.
