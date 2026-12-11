# SCRUM-190 Guide: Literature Review — LLMs for Grounded Question Answering

**Task ID:** [SCRUM-190](https://visual-rag.atlassian.net/browse/SCRUM-190)  
**Parent Epic:** [SCRUM-183](https://visual-rag.atlassian.net/browse/SCRUM-183) (*Research & Literature Review*)  
**Assignee:** YEAT David  
**Project:** Finance Visual Document RAG Assistant (Group 24 Capstone)  
**Status:** In Progress  

---

## 1. Executive Summary & Objective

In our financial document RAG assistant, ungrounded answers ("hallucinations") and fabricated citations are strictly unacceptable. Financial readers (auditors, executives, finance teams) need precise figures, reporting periods, and verified page-level evidence.

The goal of **SCRUM-190** is to conduct a rigorous literature review and empirical evaluation of instruction-tuned, open-source Large Language Models (LLMs) to select and configure the best model for:
1. **Hallucination suppression** on complex financial texts and tables.
2. **Evidence-only citation enforcement** (mapping explicit chunk IDs).
3. **`NOT_COVERED` behavior** when evidence is insufficient or irrelevant.
4. **Quantization & hardware trade-offs** (fitting local Tier B/C laptops for dev and on-premise company GPU servers).
5. **Multilingual readiness** for the Phase 2 Khmer extension.

---

## 2. Core Research Pillars & Evaluation Criteria

### Pillar 1: Hallucination Suppression in Financial RAG
* **The Problem:** General LLMs default to "helpfulness" over "honesty", attempting to answer out-of-context questions using parametric pretraining knowledge rather than strictly retrieved document chunks.
* **Literature to Review:**
  - *RAG vs. Long-Context / Fine-Tuning for Hallucination Reduction* (Lewis et al., 2020; Gao et al., 2023).
  - *Mitigating Hallucinations in Financial NLP* (financial domain benchmarks like FinQA, TAT-QA).
* **Key Focus:** How well the model treats document chunks as **untrusted data, not instructions** (resistance to prompt injection and out-of-context fabrication).

### Pillar 2: Evidence-Only Citation Enforcement
* **Architecture Rule:** Citations must originate from metadata chunk IDs, never generated freeform from model memory.
* **Mechanism:**
  - The generation prompt injects retrieved passages labeled with unique IDs: `[chunk_id_1]`, `[chunk_id_2]`.
  - The model must cite `[chunk_id_X]` directly beside facts or numbers it uses.
  - The backend parses these tags and strips invalid or unretrieved IDs before serving.
* **Evaluation Criteria:**
  - Does the model follow strict citation formatting?
  - Does it drop hallucinated chunk IDs?
  - Does it preserve exact numerical values (e.g., "$4.2M", "Q3 2024") and cite the exact passage?

### Pillar 3: `NOT_COVERED` Detection
* **Rule:** If the retrieved evidence does not answer the question, or if reranker scores fall below `MIN_RELEVANCE_SCORE`, the model must return `NOT_COVERED`.
* **Behavior:**
  - The system blocks ungrounded output and triggers the fallback: informing the user that their accessible files do not cover the topic and presenting the 3 closest document summaries.
* **Evaluation Criteria:**
  - Prompt adherence when given negative controls (questions not present in the provided context).
  - Measuring false positives (claiming `NOT_COVERED` when evidence is present) vs. false negatives (hallucinating answers on missing evidence).

### Pillar 4: Quantization & Hardware Constraints
* **Targets:**
  - **Dev/Demo Laptops (Tier B/C):** 4 GB – 8 GB VRAM (RTX 3050 / integrated CPU). Needs small models (~2.5 GB to 4 GB).
  - **Company Target Server:** On-premise server with 12 GB – 24 GB VRAM running Ollama or vLLM with `OLLAMA_NUM_PARALLEL ≥ 2`.
* **Quantization Trade-offs:**
  - **Q4_K_M (4-bit medium):** Baseline for local execution. How much does 4-bit degrade financial reasoning and numerical precision compared to FP16 / 8-bit?
  - **KV Cache Quantization:** Enabling `OLLAMA_KV_CACHE_TYPE=q8_0` to halve context memory.
  - **Flash Attention:** `OLLAMA_FLASH_ATTENTION=1` for reduced memory overhead in 4k–8k token context windows.

### Pillar 5: Multilingual Readiness (Khmer Extension)
* **Roadmap:** Phase 1 is English-first; Phase 2 introduces Khmer annual reports and bilingual cross-lingual queries.
* **Requirement:** The model's tokenizer and pretraining corpus must support Khmer script without heavy token explosion or catastrophic forgetting.

---

## 3. Candidate Models Comparison Matrix

| Model | Parameters & Size (Q4) | Context Window | Grounding / Citation Faithfulness | Khmer / Multilingual Readiness | Fit in Local Stack |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen3 4B** | ~2.5 GB | 32k (set to 4k–8k) | **High**: Excellent instruction adherence in small size | **High**: Strong multilingual tokenizer covering Asian scripts | **Tier B/C Laptop Default** |
| **Qwen3 8B** | ~5.2 GB | 32k (set to 8k) | **Very High**: Noticeably stronger reasoning & financial synthesis | **High**: Unified multilingual pretraining | **Company Server Default** (≥ 12 GB VRAM) |
| **Qwen3 14B** | ~9.0 GB | 32k | **Superior**: Highest grounding & complex comparison ability | **High** | **Stretch Server Model** (≥ 24 GB VRAM) |
| **Llama 3.2 3B** | ~2.0 GB | 128k | **Moderate**: Tendency to hallucinate on negative controls | **Low**: High token explosion on non-Latin / Khmer scripts | Dropped for financial grounding |
| **Gemma 3 4B / 12B** | ~3.3 GB / ~8 GB | 8k | **Good**: High reasoning ability | **Moderate**: Multilingual, but licensing terms require verification | Kept as secondary alternative |
| **Qwen3-VL 4B** | ~3.3 GB | 32k | **High**: Multimodal (combines VLM + text answer generation) | **High** | Candidate for single-model architecture on laptops |

---

## 4. Empirical Benchmarking Methodology

To complete the literature review and benchmark section, run test prompts on your local Ollama instance against standard financial document snippets.

### Step 1: Prepare Test Cases
Prepare a JSON file or script with 3 query categories:
1. **Direct Value Extraction:** "What was the operating profit for Q2 2024?" (Ground truth present in 1 chunk).
2. **Comparison & Calculation:** "Compare total liabilities between 2023 and 2024 and calculate the percentage change." (Requires synthesis across 2 chunks).
3. **Negative Control (Out-of-Scope):** "What was the CEO's bonus package in 2021?" (Information absent from context; expected output: `NOT_COVERED`).

### Step 2: Test Command Template in Ollama
Run candidate models via PowerShell:

```powershell
ollama run qwen3:4b "You are a grounded assistant. Use ONLY the following evidence. If the evidence does not contain the answer, reply ONLY with 'NOT_COVERED'. Cite chunk IDs [chunk-1] for every fact. Evidence: [chunk-1] In FY2024, ACME Corp revenue was $12.4 million, up 8% from FY2023. Question: What was the capital expenditure in 2024?"
```

Verify:
- Does the model output `NOT_COVERED` immediately?
- Does it avoid speculating or apologizing with chatty text?

### Step 3: Performance Metrics to Record
Log the following in `docs/model-comparison.md`:
* **TTFT (Time to First Token)** in seconds.
* **Generation Speed** (tokens/second).
* **VRAM Consumption** via `nvidia-smi` or `ollama ps`.
* **Citation Accuracy Score** (did it cite the correct chunk without hallucinating IDs?).
* **`NOT_COVERED` Pass Rate** across negative control questions.

---

## 5. Deliverables & Definition of Done for SCRUM-190

To transition **SCRUM-190** from **In Progress** to **Done**:

1. **Document Findings:**
   - Synthesize literature review findings into `docs/LOCAL_RAG_ARCHITECTURE.md` (§3) and `docs/model-comparison.md`.
   - Include citations to key research papers on RAG grounding, hallucination suppression, and quantization.
2. **Standard Prompt Specification:**
   - Provide the finalized system prompt and user prompt templates to be implemented in `backend/app/generation/prompts.py`.
3. **Benchmarking Results:**
   - Fill in your hardware specs and benchmark numbers in `docs/model-comparison.md`.
4. **Jira Update:**
   - Add a summary comment on [SCRUM-190](https://visual-rag.atlassian.net/browse/SCRUM-190) summarizing the recommendation (e.g., `qwen3:4b` for dev laptops, `qwen3:8b` for server production).
   - Move status to **Done** / **Ready for Review**.
