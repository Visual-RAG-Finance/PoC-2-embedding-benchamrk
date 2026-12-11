# Note: Evidence-Only Citation Enforcement

**Related Task:** [SCRUM-190](https://visual-rag.atlassian.net/browse/SCRUM-190)  
**Parent Doc:** [LITERATURE_REVIEW_LLM_GROUNDING.md](../../LITERATURE_REVIEW_LLM_GROUNDING.md)

---

## 1. What It Means
* **Evidence-Only Citation:** Every factual claim or financial number in the assistant's answer must be linked to an actual retrieved passage from PostgreSQL—never invented by the LLM.
* **Core Project Rule:** *Citations come from metadata, never from model text.*

---

## 2. Research Metrics (*ALCE*, Gao et al., EMNLP 2023)
The **ALCE** framework formalizes citation quality using two Natural Language Inference (NLI) metrics:
1. **Citation Recall:** What percentage of the claims in the answer are actually supported by their attached citations? *(Measures completeness / catches unsupported claims.)*
2. **Citation Precision:** Are the attached citations actually relevant and necessary for that claim? *(Catches "citation bluffing", where a model dumps irrelevant links.)*

**Key Finding from ALCE:** Even top models failed to provide full citation support for ~50% of claims on open-ended tasks, and frequently fabricated document titles or page numbers when asked to write citations in free text.

---

## 3. How Our System Enforces 100% Valid Citations
1. **Opaque Chunk IDs in Prompt:** Each retrieved chunk is labeled `[chunk-1]`, `[chunk-2]`, etc. The LLM never sees or generates raw file paths or page numbers.
2. **Inline Tagging:** The LLM is instructed to place `[chunk-X]` immediately after every figure or claim.
3. **Backend Metadata Validation:** Before sending the answer to the frontend:
   * The backend parses all `[chunk-X]` tags.
   * Any tag **not in the retrieved top-k set** is stripped/dropped.
   * Valid tags are mapped to verified `(document_id, page_number, bounding_box)` records in SQL (with an extra SQL access-control check).

---

## 4. Defense Q&A Cheat Sheet
> **Examiner:** *"How do you guarantee the page numbers shown in the UI aren't hallucinated?"*  
> **Answer:** *"Inspired by ALCE (2023), the LLM never generates page numbers or filenames. It only outputs opaque `[chunk-id]` tags. Our backend validates those IDs against the exact chunks retrieved for that request, drops any invalid ID, and resolves the real document and page number directly from PostgreSQL metadata."*
