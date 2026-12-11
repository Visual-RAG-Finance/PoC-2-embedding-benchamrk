# Chapter 5 — Cross-Encoder Reranking, Strict Grounding & Two-Gate Refusal

## 1. Why a Cross-Encoder Reranker (`bge-reranker-v2-m3`) Helps
- **Bi-encoder (`BGE-M3`):** Encodes the question and chunk **separately** into two vectors—fast for searching thousands of chunks, but misses fine word-to-word interactions.
- **Cross-encoder (`bge-reranker-v2-m3`):** Reads `[question, chunk]` **together** through full self-attention and outputs a single relevance score.
- Running it only on the **Top-20** Hybrid RRF shortlist to pick the final **Top-5** gives a precision boost (e.g., promoting `Q07` from `#6 → #3` in our Story 2 benchmark) and produces a meaningful confidence score for gating.

## 2. Real Bug We Caught: Double-Sigmoid Score Compression
In our PoC reranker, we discovered a subtle bug that is very common in RAG projects:
- Applying a second sigmoid on top of already-sigmoided `[0.0, 1.0]` scores compressed the entire output range into `[0.50, 0.731]`, distorting the `MIN_RELEVANCE_SCORE` threshold (`0.40` became `0.60`).
- **Lesson:** Always inspect the raw distribution of `CrossEncoder.predict()` outputs (logits vs. probabilities) before calibrating a relevance threshold! On native single-sigmoid `[0.0, 1.0]` scores, our recommended threshold is **`MIN_RELEVANCE_SCORE = 0.30–0.40`**.

## 3. Why Strict Grounding Requires TWO Refusal Gates
Our 24-question shared benchmark (`Q21–Q24` out-of-scope traps) proved that **one gate is never enough**:

| Out-of-Scope Type | Example | Gate 1 (`MIN_RELEVANCE_SCORE`) | Gate 2 (LLM `NOT_COVERED` Prompt) |
| :--- | :--- | :---: | :---: |
| **Missing entity** | `Q21` Tesla, `Q23` NVIDIA FY25 (not in corpus) | **Caught cleanly!** Low reranker score blocks LLM call immediately. | Backup |
| **Same-entity year/forecast trap** | `Q22` MSCI FY2026 forecast, `Q24` El Paso FY2025 (entity *is* in 2024 corpus) | **Passes through** — 2024 pages legitimately score high for MSCI/El Paso! | **Required!** Prompt forces LLM to reply `NOT_COVERED` when the exact year/fact is missing. |

## 4. Citations Must Come From Metadata — Never Model Text
- **Non-negotiable rule:** The LLM only cites **chunk IDs** from its prompt context.
- The backend **buffers the full response** (no live streaming of unvalidated tokens!), maps each `chunk_id` to `(document_name, page_number)` from PostgreSQL, and **drops any citation not in the retrieved set**. If zero valid citations remain, the answer is rejected and replaced with the `not_covered` response + 3 closest document summaries.

## 5. Key Takeaways to Remember
1. **Always check if your reranker outputs raw logits or probabilities** before tuning thresholds.
2. **Use two refusal gates:** Gate 1 saves GPU time on unrelated queries; Gate 2 catches sneaky wrong-year and forecast traps.
3. **Never trust LLM-written page numbers**—validate citations against retrieved chunk metadata before showing any text to the user.
