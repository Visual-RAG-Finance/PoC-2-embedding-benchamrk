# Note: Multilingual Readiness & Khmer Tokenization

**Related Task:** [SCRUM-190](https://visual-rag.atlassian.net/browse/SCRUM-190)  
**Parent Doc:** [LITERATURE_REVIEW_LLM_GROUNDING.md](../../LITERATURE_REVIEW_LLM_GROUNDING.md)

---

## 1. Why This Matters in Prototype 1
* Even though **Prototype 1** (M1–M4) focuses on **English** financial PDFs, **Prototype 2** (M5–M6) must support:
  1. Khmer financial PDFs and Khmer questions.
  2. Cross-lingual QA (English questions on Khmer PDFs, and Khmer questions on English PDFs), answering in the **question's language**.
* Choosing a multilingual-ready LLM and embedding model now prevents re-architecting the stack in M5.

---

## 2. Token Fertility & Script Coverage
* **Token Fertility:** How many tokens a tokenizer needs to represent one word.
* Western-centric models (e.g., **Llama 3.2**) have small vocabularies tuned for Latin scripts. When fed **Khmer script**, they break characters into individual UTF-8 bytes, causing **token explosion** (3×–5× more tokens per sentence), which wastes context window space and slows generation.
* **Qwen3 (Qwen Team, 2025):**
  * Trained on **36 trillion tokens** across **119 languages and dialects**, explicitly including **Khmer**.
  * Paired with **BAAI/bge-m3** (dense multilingual embeddings) and **BAAI/bge-reranker-v2-m3**, the entire retrieval + generation pipeline stays unified from Phase 1 to Phase 2.

---

## 3. License Advantage
* **Qwen3** is released under **Apache 2.0**, permitting unrestricted on-premise commercial deployment for any company, unlike Gemma's custom terms or Llama's community license thresholds.

---

## 4. Defense Q&A Cheat Sheet
> **Examiner:** *"Why did you pick Qwen3 over Llama 3.2 or Mistral?"*  
> **Answer:** *"Two reasons: First, Qwen3 supports 119 languages including Khmer, so we won't have to swap our LLM or re-tune prompts when adding Khmer in Prototype 2. Second, Qwen3 is Apache 2.0 licensed, making it clean for on-premise enterprise deployment."*
