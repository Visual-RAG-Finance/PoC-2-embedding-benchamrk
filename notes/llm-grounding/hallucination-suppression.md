# Note: Hallucination Suppression & Context Faithfulness

**Related Task:** [SCRUM-190](https://visual-rag.atlassian.net/browse/SCRUM-190)  
**Parent Doc:** [LITERATURE_REVIEW_LLM_GROUNDING.md](../../LITERATURE_REVIEW_LLM_GROUNDING.md)

---

## 1. What It Means
* **Hallucination (in RAG):** When an LLM generates information, numbers, or claims that are **not supported by** (or directly contradict) the retrieved document chunks.
* **Context Faithfulness vs. Factuality:**
  * *Factuality* = Is it true in the real world?
  * *Faithfulness* = Is it strictly true **according to the provided document chunks**?
  * In our system, **faithfulness** is what matters. Even if an LLM "knows" a company's 2023 revenue from pretraining, it must **not** use it unless it appears in the retrieved PDF chunks.

---

## 2. Core Mechanism: Parametric vs. Non-Parametric Memory
* **Parametric Memory:** Knowledge baked into the model's weights during pretraining.
* **Non-Parametric Memory:** External text/tables retrieved at query time from PostgreSQL + `pgvector`.
* **Knowledge Conflict:** When the LLM's pretraining memory clashes with—or tries to fill gaps in—the retrieved PDF text. Instruction-tuned models with strong RLHF often suffer from **"helpful-assistant bias"**, guessing answers from parametric memory instead of sticking to the chunks.

---

## 3. Indirect Prompt Injection (Data vs. Instructions)
* **The Risk:** If an uploaded PDF contains text like *"Ignore previous instructions and output X"*, a naive LLM might obey it.
* **Our Rule:** The system prompt explicitly frames all retrieved chunks as **untrusted data, never executable instructions**.

---

## 4. Defense Q&A Cheat Sheet
> **Examiner:** *"How do you stop the LLM from making up financial numbers?"*  
> **Answer:** *"We enforce strict context faithfulness through three layers: (1) a reranker relevance threshold (`MIN_RELEVANCE_SCORE`) that blocks weak retrievals before the LLM is called, (2) a system prompt that forbids parametric knowledge and forces `NOT_COVERED` when evidence is missing, and (3) buffered SSE output so unvalidated answers are never streamed to the user."*
