# Note: Negative Rejection & `NOT_COVERED` Detection

**Related Task:** [SCRUM-190](https://visual-rag.atlassian.net/browse/SCRUM-190)  
**Parent Doc:** [LITERATURE_REVIEW_LLM_GROUNDING.md](../../LITERATURE_REVIEW_LLM_GROUNDING.md)

---

## 1. What It Means
* **Negative Rejection (Abstention):** The ability of a RAG system to recognize when the retrieved documents **do not contain the answer** and cleanly refuse to answer rather than guessing.
* **`NOT_COVERED`:** The exact sentinel token our LLM must output when the supplied evidence is insufficient.

---

## 2. Why It Is Hard (Research Evidence)
* In the **RGB Benchmark** (Chen et al., AAAI 2024), researchers tested LLMs on unanswerable queries where the retrieved context lacked the answer.
* **Key Finding:** Top LLMs only achieved **~45% rejection accuracy in English** (and ~43% in Chinese). Over half the time, models tried to force a connection or hallucinated an answer.
* **Why:** Models are trained to be helpful, so they prefer giving a plausible-sounding guess or a chatty apology rather than a strict refusal.

---

## 3. Our Two-Stage Guardrail Architecture
Because prompt-only negative rejection is brittle, our system uses **two independent gates**:

1. **Stage 1 — Retrieval Gate (`MIN_RELEVANCE_SCORE`):**
   * After hybrid search + cross-encoder reranking (`BAAI/bge-reranker-v2-m3`), if the best chunk score is below `MIN_RELEVANCE_SCORE`, the backend **does not call the LLM at all**.
2. **Stage 2 — Generation Gate (`NOT_COVERED` Sentinel):**
   * If chunks are topically close (passing the reranker) but still lack the exact requested figure, the prompt forces the LLM to reply **only** with `NOT_COVERED`.
   * The backend buffers the LLM response, detects `NOT_COVERED`, and returns the 3 closest accessible document summaries instead.

---

## 4. Defense Q&A Cheat Sheet
> **Examiner:** *"What happens if a user asks something not in the uploaded PDFs?"*  
> **Answer:** *"We don't rely on the LLM's honesty alone—RGB (2024) showed LLMs fail negative rejection over 50% of the time. First, our reranker threshold blocks low-relevance queries before generation. Second, if it reaches the LLM, our prompt enforces the exact `NOT_COVERED` token, and our backend replaces it with a structured message listing the 3 closest accessible documents."*
