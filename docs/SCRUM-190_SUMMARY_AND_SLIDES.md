# SCRUM-190 Executive Summary & Midterm Presentation Slides

**Jira Task:** [SCRUM-190](https://visual-rag.atlassian.net/browse/SCRUM-190) (*In Review*)  
**Next Task:** [SCRUM-193](https://visual-rag.atlassian.net/browse/SCRUM-193) (*OCR Technology Investigation: Qwen2.5-VL vs Tesseract — In Progress*)  
**Presenter:** YEAT David (Group 24 Capstone)  
**Full Academic Reference Paper:** [ACADEMIC_LITERATURE_REVIEW_GROUNDED_QA.md](ACADEMIC_LITERATURE_REVIEW_GROUNDED_QA.md)

---

## Part A: 2-Minute Executive Summary (To Close SCRUM-190)

### What We Investigated
We reviewed peer-reviewed RAG literature and official model reports for four local open-weight LLMs (**`Qwen3:8B`**, **`Qwen3:4B`**, **`Gemma 3:4B IT`**, and **`Llama 3.1:8B Instruct`**) across four requirements:
1. **Hallucination Suppression**
2. **Evidence-Only Citation Enforcement**
3. **`NOT_COVERED` Detection & Abstention**
4. **Quantization Trade-offs (`FP16` → `INT8` → `INT4`)**

### Key Takeaways (What Actually Matters)
1. **Prompting alone is not safe:** Even strong LLMs fail to abstain over half the time when evidence is missing (~45% English negative rejection in *RGB*, Chen et al., 2024) and lose facts buried in long contexts (*Lost in the Middle*, Liu et al., 2024).
   * **Fix:** Two-stage guardrail — reranker score threshold (`MIN_RELEVANCE_SCORE`) + strict `NOT_COVERED` prompt.
2. **Citations must be verified in code, not trusted from text:** *ALCE* (Gao et al., 2023) shows models omit or bluff citations ~50% of the time in open generation.
   * **Fix:** Model outputs opaque `[chunk-id]` tags only; FastAPI maps and verifies them against PostgreSQL metadata.
3. **4-bit quantization is viable, but watch math & Khmer:** *Jin et al. (2024)* show 4-bit preserves general English knowledge, but *Marchisio et al. (2024)* warn automated metrics hide steep drops in **human quality (1.7% vs. 16.0%)**, **math**, and **non-Latin scripts**.
   * **Fix:** Use `Q4_K_M` / `AWQ` + `q8_0` KV cache, keep Qwen3 thinking mode OFF for low latency, and test Khmer outputs with human review.
4. **Model Choice & Academic Honesty:** Direct 4-way RAG citation/`NOT_COVERED` benchmarks across these exact checkpoints do not yet exist in published literature. Based on verified specs:
   * **`Qwen3:4B` / `Qwen3:8B`**: Best fit for our stack (**Apache 2.0**, **119 languages incl. Khmer**, fits laptop 4 GB VRAM & server 12 GB+ VRAM).
   * **`Gemma 3:4B IT`**: Strong runner-up with native SigLIP vision & official `QAT-int4`, but uses custom *Gemma Terms of Use*.
   * **`Llama 3.1:8B Instruct`**: Solid English 8B baseline, but officially supports only 8 languages (excludes Khmer).

---

## Part B: Midterm Presentation Slides (6 Slides)

---

### Slide 1: Title — Grounded LLM Literature Review (`SCRUM-190`)

#### Slide Visual & Layout:
* **Title:** Evaluating Open-Weight LLMs for Grounded Financial QA
* **Subtitle:** Hallucination Suppression, Citations, `NOT_COVERED`, & Quantization (`SCRUM-190`)
* **4 Pillar Cards:**
  * 🛡️ **Hallucination Suppression** — Answer *only* from retrieved evidence
  * 📎 **Citation Enforcement** — Traceable `[chunk-id]` → document + page
  * 🚫 **`NOT_COVERED` Abstention** — Refuse safely when evidence is missing
  * ⚡ **Quantization Trade-offs** — Run locally (`4–12 GB VRAM`) without losing accuracy

#### Speaker Talking Points (30 sec):
> *"For SCRUM-190, I reviewed published NLP research and official technical reports for four local open-weight models—Qwen3 8B, Qwen3 4B, Gemma 3 4B, and Llama 3.1 8B—to make sure our Visual RAG assistant stays accurate, cites real evidence, refuses when information is missing, and runs efficiently on local hardware."*

---

### Slide 2: Why Standard LLMs Fail in Financial RAG

#### Slide Visual & Layout:
* **4 Proven Risks from Literature:**
  1. **Context Faithfulness Fails:** *RAGTruth* (Niu et al., 2024) & *Lost in the Middle* (Liu et al., 2024) show LLMs still distort text and miss middle-context evidence.
  2. **Financial Math Drift:** *FinQA* (Chen et al., 2021) & *TAT-QA* (Zhu et al., 2021) show LLMs mix up fiscal years and table units.
  3. **Citation Bluffing:** *ALCE* (Gao et al., 2023) found LLMs failed full citation support on **~50%** of open-ended claims.
  4. **Weak Abstention:** *RGB Benchmark* (Chen et al., 2024) found top LLMs rejected only **~45%** of unanswerable English queries—guessing over half the time.

#### Speaker Talking Points (45 sec):
> *"The biggest lesson from the literature is that simply giving an LLM retrieved PDF chunks is not enough. In the RGB benchmark, top models guessed over 50% of the time instead of refusing unanswerable questions. In ALCE, models missed supporting citations about half the time. And in FinQA and TAT-QA, financial tables caused year-mixing and math errors. That proves we cannot rely on prompting alone."*

---

### Slide 3: How Our Architecture Solves These Risks

#### Slide Visual & Layout:
* **3-Layer Defense Diagram:**
  1. **Before LLM (`NOT_COVERED` Gate 1):** Reranker threshold (`MIN_RELEVANCE_SCORE`) blocks weak retrievals before calling the LLM.
  2. **During LLM (`NOT_COVERED` Gate 2 + Chunk IDs):** Strict system prompt forces `NOT_COVERED` on missing info and `[chunk-id]` tags on every fact.
  3. **After LLM (Code Verification):** Backend strips any invalid chunk ID, resolves verified document + page from PostgreSQL, and buffers SSE output until validated.

#### Speaker Talking Points (30 sec):
> *"To fix those weaknesses, our system uses three code-enforced guardrails. First, a reranker threshold blocks low-relevance queries before the LLM runs. Second, the LLM can only output opaque chunk IDs—never page numbers from memory—or the exact token `NOT_COVERED`. Third, our backend validates every citation against PostgreSQL before showing the answer."*

---

### Slide 4: Target Model Comparison (`Qwen3`, `Gemma 3`, `Llama 3.1`)

#### Slide Visual & Layout:

| Model | Size (`Q4_K_M`) | Context | Khmer Support | License | Fit for Our Stack |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen3:8B`** | ~5.2 GB | 32K (128K YaRN) | **Yes (119 langs)** | **Apache 2.0** | **Company Server Default** |
| **`Qwen3:4B`** | ~2.5 GB | 32K (`-2507`: 256K) | **Yes (119 langs)** | **Apache 2.0** | **Dev Laptop Default** |
| **`Gemma 3:4B IT`** | ~3.3 GB | 128K (5:1 sliding) | **Yes (140+ langs)** | Gemma Terms | Strong multimodal + QAT runner-up |
| **`Llama 3.1:8B`** | ~4.9 GB | 128K | **No** (8 official langs) | Llama Community | Mature English baseline only |

*Note: Direct 4-way RAG citation/`NOT_COVERED` scores are **not established in published literature**—we test them directly in our next validation step.*

#### Speaker Talking Points (45 sec):
> *"Comparing our four target models: Qwen3 4B and 8B stand out for our project because they use the permissive Apache 2.0 license, fit both 4 GB laptops and 12 GB servers, and support 119 languages including Khmer for Phase 2. Gemma 3 4B is a strong runner-up with native vision and official QAT 4-bit checkpoints, though under custom terms. Llama 3.1 8B only officially supports 8 languages and excludes Khmer. Because no paper has benchmarked all four on strict RAG citations yet, our next step is running a controlled test."*

---

### Slide 5: Quantization Trade-offs (`FP16` vs. `INT8` vs. `INT4`)

#### Slide Visual & Layout:
* **Why Quantize?** Shrinks 8B models from **~16 GB (`FP16`) → ~5.2 GB (`Q4_K_M`)** to run locally.
* **Key Findings:**
  * *Jin et al. (2024):* 4-bit keeps general English accuracy; a **larger quantized model (8B INT4)** often beats a smaller unquantized one (4B FP16).
  * *Lin et al. (2024, AWQ):* Protecting top ~1% salient weights preserves reasoning.
  * *Marchisio et al. (2024) Warning:* Automated benchmarks mask drops in **human evaluation (1.7% vs. 16.0%)**, **math**, and **non-Latin scripts**.
* **Our Config:** `Q4_K_M` (dev) / `AWQ` (server) + `q8_0` KV-cache + **Thinking Mode OFF** for fast response.

#### Speaker Talking Points (35 sec):
> *"For local deployment, 4-bit quantization shrinks an 8B model from 16 GB down to ~5.2 GB. Research shows 4-bit keeps general English accuracy well—and an 8B quantized model often outperforms a 4B full-precision model. However, Marchisio et al. warn that 4-bit hurts math and non-Latin scripts more than automated scores show, so we protect accuracy by testing with thinking mode off, `q8_0` KV-cache, and human checks on Khmer later."*

---

### Slide 6: Conclusion & Transition to Next Task (`SCRUM-193`)

#### Slide Visual & Layout:
* **3 Key Outcomes of `SCRUM-190`:**
  1. Literature evidence synthesized + documented (**27 verified references**).
  2. Controlled **Generator-Only vs. End-to-End** test plan ready (`BF16` vs. `INT8` vs. `INT4`).
  3. Recommended baseline confirmed: **`qwen3:4b`** (laptop) / **`qwen3:8b`** (server).
* **Moving to Next SCRUM Task (`SCRUM-193`):**
  * **OCR Technology Investigation:** Comparing **`Qwen2.5-VL`** vs. **`Tesseract`** for scanned financial PDFs, tables, and Khmer readiness.

#### Speaker Talking Points (30 sec):
> *"In summary, SCRUM-190 confirmed why we need two-stage `NOT_COVERED` guardrails, backend citation validation, and Qwen3 as our primary open-weight LLM family. With this review in review, I am now moving into SCRUM-193 to investigate OCR technologies—specifically comparing Qwen2.5-VL against Tesseract for scanned financial documents."*

---

## Quick Checklist Before Moving to `SCRUM-193`
* **Jira (`SCRUM-190`):** Already in `In Review` — paste Part A above as a Jira comment if your team wants a concise summary on the ticket, or move to `Done` after review.
* **Next Focus (`SCRUM-193`):** *OCR Technology Investigation (`Qwen2.5-VL` vs. `Tesseract`)* is now `In Progress`.
