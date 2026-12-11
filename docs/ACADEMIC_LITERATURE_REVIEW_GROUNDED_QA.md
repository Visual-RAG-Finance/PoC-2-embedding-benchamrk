# Title Page

**Title:** Comparative Literature Review of Instruction-Tuned Open-Weight Large Language Models for Evidence-Grounded Question Answering: Hallucination Suppression, Evidence-Only Citation Enforcement, NOT_COVERED Detection, and Quantization Trade-offs

**Author:** [Author Name Placeholder]  
**Affiliation:** [Department / University Name Placeholder]  
**Course / Project Context:** Visual RAG Document Assistant Research Initiative  
**Submission Date:** November 26, 2026  

---

## Abstract

**Background:** Retrieval-Augmented Generation (RAG) has emerged as the primary architectural paradigm for deploying Large Language Models (LLMs) in knowledge-intensive and domain-specific question answering (QA), such as corporate financial and technical document analysis. However, supplying retrieved passages in a model's context window does not guarantee factual adherence.

**Problem Statement:** In high-stakes Visual RAG Document Assistants, instruction-tuned open-weight LLMs frequently exhibit faithfulness hallucinations, fabricate or misattribute citations, fail to abstain when retrieved evidence is insufficient, and suffer non-uniform capability degradation under low-bit quantization required for local deployment.

**Review Objective:** This literature review synthesizes peer-reviewed NLP research and official technical documentation to evaluate four open-weight instruction-tuned model configurations—`Qwen3:8B`, `Llama 3.1:8B Instruct`, `Gemma 3:4B IT`, and `Qwen3:4B`—against four core research questions: hallucination suppression (RQ1), evidence-only citation enforcement (RQ2), `NOT_COVERED` detection and abstention (RQ3), and quantization trade-offs (RQ4).

**Research Approach:** A structured, theme-driven literature search was conducted across ACL Anthology, arXiv, NeurIPS/ICML/AAAI proceedings, ACM Digital Library, and official developer documentation. Verified primary sources were synthesized into a comparative technical matrix, a cross-study literature matrix, a formal evaluation metric suite, and a controlled experimental design.

**Main Findings:** Published benchmarks demonstrate that prompt-only grounding and abstention remain brittle across contemporary LLMs: negative rejection rates fall below 50% on unanswerable queries in the RGB benchmark, and unverified citation generation exhibits substantial recall and precision gaps in ALCE. Post-training 4-bit quantization preserves general linguistic perplexity on high-resource English benchmarks, yet disproportionately degrades multi-step numerical reasoning and non-Latin multilingual performance under human evaluation. Critically, direct head-to-head empirical comparisons of `Qwen3:8B`, `Llama 3.1:8B Instruct`, `Gemma 3:4B IT`, and `Qwen3:4B` on identical evidence-grounded QA, claim-level citation, and `NOT_COVERED` tasks are not established in available literature.

**Research Implications:** Reliable Visual RAG deployment requires separating citation generation from deterministic metadata verification, pairing reranker score thresholding with generation-level abstention, and executing controlled generator-only versus end-to-end experiments across quantization precisions prior to selecting a production model.

**Keywords:** Retrieval-Augmented Generation, Grounded Question Answering, Hallucination Suppression, Citation Attribution, Selective Prediction, Model Quantization, Open-Weight LLMs, Visual RAG

---

## 1. Introduction

### 1.1 Background of LLMs and Retrieval-Augmented Generation

Large Language Models (LLMs) pretrained on web-scale corpora demonstrate strong syntactic fluency and zero-shot generalization, yet their parametric knowledge remains static, opaque, and prone to fabrication (Ji et al., 2023). Retrieval-Augmented Generation (RAG) mitigates these limitations by conditioning autoregressive generation on non-parametric evidence retrieved dynamically from an external document store (Lewis et al., 2020). In enterprise and academic document assistants—particularly Visual RAG systems that ingest PDFs containing narrative prose, structured tables, charts, and scanned pages—RAG enables traceable responses tied to local organizational repositories without exposing confidential documents to external cloud APIs.

### 1.2 Importance of Grounded Document Question Answering

In domain-specific document QA, such as financial statement analysis or regulatory compliance review, conversational helpfulness is secondary to epistemic reliability. Users require answers derived exclusively from authorized source passages, accompanied by verifiable page-level citations and explicit abstention when supporting evidence is absent. Unlike open-domain chatbots where plausible general knowledge may be acceptable, an ungrounded claim or misattributed figure in a document-grounded system constitutes a critical system failure (Huang et al., 2025; Chen et al., 2021; Zhu et al., 2021).

### 1.3 Research Problem

Despite widespread adoption of instruction-tuned open-weight models in local RAG deployments (e.g., via Ollama or vLLM), architectural and empirical uncertainties persist. First, instruction-tuned models exhibit a helpfulness prior induced by alignment training (Ouyang et al., 2022), causing them to extrapolate from parametric memory rather than abstain when retrieved context is incomplete (Chen et al., 2024). Second, generating inline citation markers does not ensure that the cited passage semantically entails the stated claim (Gao et al., 2023; Rashkin et al., 2023). Third, consumer and single-server hardware constraints typically necessitate 4-bit or 8-bit quantization, whose interaction with strict grounding, citation accuracy, and multilingual scripts remains unevenly characterized (Jin et al., 2024; Marchisio et al., 2024).

### 1.4 Research Objectives and Research Questions

The objective of this review is to critically examine the theoretical foundations, published empirical evidence, and methodological gaps surrounding four compact open-weight instruction-tuned models (`Qwen3:8B`, `Llama 3.1:8B Instruct`, `Gemma 3:4B IT`, and `Qwen3:4B`) for grounded document QA. The study is organized around four research questions:

* **RQ1 — Hallucination Suppression:** How effectively do instruction-tuned open-weight LLMs suppress hallucinations and unsupported claims when answering questions using retrieved document evidence?
* **RQ2 — Evidence-Only Citation Enforcement:** How reliably can instruction-tuned LLMs generate citations that accurately support their factual statements using only provided document evidence?
* **RQ3 — `NOT_COVERED` Detection and Abstention:** How effectively can instruction-tuned LLMs identify questions that cannot be answered from the available document evidence and abstain via a structured `NOT_COVERED` response?
* **RQ4 — Quantization Trade-offs:** How does quantization affect the reliability, instruction-following capability, citation quality, abstention behavior, and computational efficiency of instruction-tuned open-weight LLMs?

### 1.5 Scope and Contributions

This review focuses on open-weight 4B-to-8B parameter instruction-tuned models suitable for local inference within a Visual RAG Document Assistant. Its contributions are: (1) a verified thematic synthesis of hallucination, citation, abstention, and quantization literature; (2) a checkpoint-verified comparative profile of the four target models explicitly distinguishing published specifications from unverified comparative claims; (3) a mathematically defined evaluation framework; (4) a structured research gap analysis; and (5) a reproducible experimental design for generator-only and end-to-end validation.

---

## 2. Theoretical Background

### 2.1 Large Language Models and Instruction Tuning

Autoregressive decoder-only Transformer LLMs predict next-token probability distributions parameterized by pretraining weights. Because raw language modeling optimizes likelihood over diverse web text rather than user intent, models undergo post-training alignment—typically Supervised Fine-Tuning (SFT) on demonstration pairs followed by preference optimization such as Reinforcement Learning from Human Feedback (RLHF) or Direct Preference Optimization (DPO) (Ouyang et al., 2022; Grattafiori et al., 2024). While alignment improves instruction adherence, it simultaneously rewards decisive, fluent responses, creating tension with strict abstention when external evidence is missing.

### 2.2 Retrieval-Augmented Generation

Formalized by Lewis et al. (2020), RAG augments a parametric generator with a non-parametric retriever $R(q, \mathcal{D}) \rightarrow \mathcal{C}_k$, where query $q$ retrieves a top-$k$ subset of evidence chunks $\mathcal{C}_k \subset \mathcal{D}$ from corpus $\mathcal{D}$. Generation is conditioned on $(q, \mathcal{C}_k)$. In Visual RAG pipelines, $\mathcal{D}$ comprises both extracted textual segments and multimodal visual representations (e.g., table crops, charts, and OCR-processed scanned pages), introducing structural complexity beyond plain-text corpora (Zhu et al., 2021).

### 2.3 Hallucinations in Grounded Generation

Ji et al. (2023) and Huang et al. (2025) categorize LLM hallucinations into two primary classes:
1. **Factuality Hallucinations:** Outputs that contradict verifiable world knowledge.
2. **Faithfulness Hallucinations:** Outputs that contradict, distort, or lack support from the supplied source context $\mathcal{C}_k$, even if factually plausible in external world knowledge.

Within grounded RAG, faithfulness hallucinations encompass intrinsic contradictions (misstating retrieved figures or entities) and extrinsic fabrications (introducing claims absent from $\mathcal{C}_k$).

### 2.4 Evidence Grounding and Citation Enforcement

Evidence grounding requires that every factual proposition $s_i$ in response $Y$ be entailed by one or more retrieved passages. Rashkin et al. (2023) formalize this via **Attributable to Identified Sources (AIS)**, establishing human-verified entailment criteria. Generating a citation marker (e.g., `[1]` or `[chunk-id]`) is a surface formatting behavior; verifying that the cited chunk actually entails claim $s_i$ is a semantic entailment problem (Gao et al., 2023; Yue et al., 2023).

### 2.5 Abstention and `NOT_COVERED` Detection

Selective prediction—allowing a model to abstain rather than output a low-confidence error—was formalized in extractive QA by Rajpurkar et al. (2018) through SQuAD 2.0 and extended to out-of-domain shift by Kamath et al. (2020). In this review, **`NOT_COVERED`** is defined as a deterministic system response indicating that the supplied document evidence $\mathcal{C}_k$ is insufficient to answer the user's question $q$. Distinguishing *genuinely unanswerable queries* (missing from corpus $\mathcal{D}$) from *retrieval failures* (present in $\mathcal{D}$ but absent from $\mathcal{C}_k$) is essential for diagnosing RAG errors.

### 2.6 Model Quantization

Post-training quantization (PTQ) and Quantization-Aware Training (QAT) reduce memory footprint and memory-bandwidth bottlenecks by mapping high-precision 16-bit floating-point (`FP16`/`BF16`) weights, activations, or key-value (KV) caches into lower-bit representations (`INT8`, `INT4`, or `FP8`) (Dettmers et al., 2022; Frantar et al., 2023; Lin et al., 2024; Hooper et al., 2024). Because autoregressive decoding is predominantly memory-bandwidth bound, weight and KV-cache compression directly governs local feasibility on consumer GPUs and CPUs.

---

## 3. Literature Review Methodology

### 3.1 Review Design and Transparency

This study adopts a **structured, theme-driven narrative literature review** rather than an exhaustive systematic review (e.g., full PRISMA meta-analysis). Because the target model releases (`Llama 3.1` in July 2024; `Gemma 3` in March 2025; `Qwen3` in May–July 2025) are recent relative to peer-reviewed publication cycles, primary technical reports and official model cards were combined with peer-reviewed NLP conference and journal literature.

### 3.2 Databases, Search Strategy, and Search Terms

Searches were conducted across **ACL Anthology**, **arXiv**, **Google Scholar**, **Semantic Scholar**, **NeurIPS/ICML/AAAI Proceedings**, **ACM Digital Library**, and **official Hugging Face / developer model repositories** (Alibaba Qwen, Meta Llama, Google DeepMind Gemma). Representative Boolean search combinations included:
* `("Retrieval-Augmented Generation" OR "grounded question answering") AND ("hallucination" OR "faithfulness")`
* `("citation generation" OR "attribution") AND ("Large Language Models" OR "NLI" OR "entailment")`
* `("abstention" OR "negative rejection" OR "unanswerable questions") AND ("RAG" OR "selective QA")`
* `("quantization" OR "GPTQ" OR "AWQ" OR "GGUF" OR "KV cache") AND ("LLM" OR "multilingual" OR "reasoning")`
* Checkpoint verification queries for `"Qwen3 Technical Report"`, `"The Llama 3 Herd of Models"`, and `"Gemma 3 Technical Report"`.

### 3.3 Inclusion Criteria, Exclusion Criteria, and Classification

* **Inclusion Criteria:** (a) Peer-reviewed papers, foundational arXiv preprints with high community adoption, or official model technical reports/cards; (b) explicit focus on grounded generation, attribution/citation, abstention, evaluation biases, or LLM quantization; (c) verifiable authorship, publication year, and identifier (DOI, arXiv ID, or official repository).
* **Exclusion Criteria:** Non-technical blog posts, unverified secondary summaries lacking primary citations, and proprietary cloud-only benchmarks without open-weight architectural relevance.
* **Classification:** Retained sources were organized into four thematic clusters corresponding to RQ1–RQ4, alongside a checkpoint verification audit for the four target models.

---

## 4. Literature Review and Thematic Analysis

### 4.1 Theme 1: Hallucination Suppression (RQ1)

Foundational surveys by Ji et al. (2023) and Huang et al. (2025) establish that hallucinations stem from data artifacts, training misalignment, and decoding uncertainty. Crucially, providing retrieved evidence does not eliminate ungrounded generation. Niu et al. (2024) constructed **RAGTruth**, a word-level human-annotated corpus of roughly 18,000 RAG responses, demonstrating that even instruction-tuned models exhibit frequent subtle distortions, unsupported extrapolations, and contradictions against supplied passages.

Two structural factors govern RAG faithfulness:
1. **Parametric Prior Interference:** When retrieved text is noisy, sparse, or contradicts pretraining priors, models frequently default to memorized knowledge (Chen et al., 2024). Asai et al. (2024) addressed this in **Self-RAG** by training a generator to emit explicit reflection tokens (`[IsRel]`, `[IsSup]`, `[IsUse]`) that critique retrieval relevance and output support during decoding, outperforming standard instruction-tuned baselines on factual grounding.
2. **Positional Context Degradation:** Liu et al. (2024) demonstrated the **"Lost in the Middle"** effect, showing that LLMs exhibit U-shaped attention utilization across long contexts: accuracy degrades sharply when critical evidence appears in the middle of a multi-document prompt rather than at the beginning or end. Consequently, expanding nominal context windows (e.g., to 128K tokens) does not automatically translate to uniform evidence utilization.

In domain-specific numerical contexts such as financial PDFs, Chen et al. (2021) (**FinQA**) and Zhu et al. (2021) (**TAT-QA**) show that models frequently conflate fiscal periods, misread table headers, or hallucinate intermediate arithmetic steps when synthesizing tabular and textual evidence. Verification methods such as **FActScore** (Min et al., 2023)—which decomposes long-form outputs into atomic facts verified against reference passages—confirm that surface fluency masks high rates of atomic factual error.

### 4.2 Theme 2: Evidence-Only Citation Enforcement (RQ2)

A critical distinction in RAG research separates **citation generation** (emitting syntactically valid markers such as `[1]`) from **citation verification** (confirming that the cited passage semantically entails the claim). Rashkin et al. (2023) introduced the **AIS** framework to standardize human evaluation of whether generated claims are attributable to identified sources, highlighting that fluent responses often contain unattributed world-knowledge leakage.

To evaluate automated citation generation, Gao et al. (2023) introduced **ALCE**, measuring **Citation Recall** (whether statements are jointly entailed by their cited passages via Natural Language Inference [NLI]) and **Citation Precision** (whether each cited passage is necessary and non-redundant). Their evaluation across ASQA, QAMPARI, and ELI5 revealed that even strong models failed to provide full citation support for roughly half of their claims on open-ended synthesis tasks. Similarly, Yue et al. (2023) (**AttrScore**) demonstrated that off-the-shelf LLM prompting struggles to distinguish *attributable*, *extrapolatory*, and *contradictory* citations reliably without specialized fine-tuning on NLI and fact-verification tasks.

For document assistants, these findings carry a clear architectural implication: allowing an LLM to generate document titles, section headers, or page numbers directly from free text invites fabrication. Enforcing structured generation over **opaque, request-scoped chunk identifiers** (e.g., `[chunk-3]`), followed by deterministic backend validation against retrieved SQL metadata and optional NLI entailment checks, isolates formatting compliance from metadata integrity.

### 4.3 Theme 3: `NOT_COVERED` Detection and Abstention (RQ3)

Abstaining on unanswerable queries has long exposed calibration weaknesses in neural QA. Rajpurkar et al. (2018) showed that adding adversarially plausible unanswerable questions in **SQuAD 2.0** caused sharp F1 drops because models latched onto superficial lexical overlap. Kamath et al. (2020) further demonstrated that under domain shift, QA models become severely **overconfident** on out-of-distribution inputs, rendering naive output-probability thresholds unreliable without dedicated calibration.

In the LLM-RAG era, Chen et al. (2024) evaluated **negative rejection** within the **RGB benchmark** across English and Chinese corpora. When supplied exclusively with irrelevant or non-answering retrieved passages, representative LLMs exhibited weak negative rejection—top evaluated systems achieved only ~45% rejection accuracy in English and ~43% in Chinese, frequently fabricating connections or relying on parametric knowledge instead of abstaining.

Moreover, system-level evaluation must separate two distinct causes of `NOT_COVERED`:
* **Missing Source Information:** The answer genuinely does not exist in corpus $\mathcal{D}$ (correct abstention).
* **Retrieval Failure:** The answer exists in $\mathcal{D}$ (e.g., inside an unparsed table or missed by top-$k$ dense/sparse search), so $\mathcal{C}_k$ lacks it. If the generator correctly outputs `NOT_COVERED` given $\mathcal{C}_k$, the generator succeeded at faithfulness while the retriever failed at recall. Conversely, **false abstention** occurs when $\mathcal{C}_k$ contains the answer (often buried in the middle of long contexts or complex tables) yet the generator wrongly emits `NOT_COVERED`.

### 4.4 Theme 4: Quantization Trade-offs (RQ4)

#### General Quantization Mechanics and Trade-offs
Quantizing weights and activations shrinks VRAM footprint and accelerates memory-bound decoding, but introduces non-uniform errors across architectures and tasks:
* **INT8 Mixed-Precision & Activation Smoothing:** Dettmers et al. (2022) (**LLM.int8()**) identified emergent systematic outlier features in Transformer activations above ~6.7B parameters; isolating outlier dimensions in FP16 while quantizing >99.9% of weights/activations to INT8 prevented catastrophic degradation. Xiao et al. (2023) (**SmoothQuant**) migrated quantization difficulty from spiky activations into weights via mathematical scaling, enabling hardware-efficient W8A8 inference.
* **INT4 Weight Quantization (GPTQ, AWQ, GGUF):** Frantar et al. (2023) (**GPTQ**) used approximate second-order Hessian updates for 3-bit/4-bit weight compression. Lin et al. (2024) (**AWQ**) demonstrated that protecting only ~1% of activation-salient weight channels via per-channel scaling avoids overfitting to calibration sets and preserves instruction-following and multimodal generalization better than reconstruction-only methods. In local CPU/hybrid ecosystems (`llama.cpp` / Ollama), **GGUF K-quants** (such as `Q4_K_M`, averaging ~4.89 bits per weight) apply mixed-precision allocation across layers, retaining higher bit-widths on sensitive attention and projection tensors.
* **KV-Cache Quantization:** During long-context RAG (e.g., 4K–32K+ tokens), KV-cache memory scales linearly with sequence length and batch size, often exceeding weight memory. Hooper et al. (2024) (**KVQuant**) showed that per-channel key quantization and non-uniform data representations enable sub-4-bit KV-cache compression with minimal perplexity loss.

#### Behavioral Degradation: Reasoning, Multilingual Scripts, and Latency
Jin et al. (2024) evaluated diverse PTQ strategies across ten benchmarks for instruction-tuned LLMs, finding that 4-bit quantization largely preserves general knowledge performance, perplexity correlates reasonably with standard benchmarks, and larger quantized models often outperform smaller unquantized models—though memory savings do not automatically produce decoding speedups without optimized kernels. Crucially, however, Marchisio et al. (2024) exposed major blind spots in standard English automated evaluations:
1. **Human vs. Automated Evaluation Gap:** In Japanese, a modest 1.7% automated benchmark drop translated into a **16.0% human-evaluated performance drop**.
2. **Non-Latin Script Vulnerability:** Non-Latin scripts suffered significantly heavier degradation under 4-bit quantization than Latin-script English.
3. **Task Sensitivity:** Mathematical and multi-step reasoning tasks degraded substantially faster under low-bit compression than factual recall or surface fluency.

#### Direct Evidence on the Four Target Models
With respect to the specific target models: Google DeepMind directly evaluated **Quantization-Aware Training (QAT)** on `Gemma 3` (including 4B), reporting that short QAT fine-tuning (~5,000 steps) targeting `int4` and `FP8` formats reduces memory roughly 3× while preserving near-BF16 benchmark quality (Gemma Team, 2025). By contrast, systematic peer-reviewed experiments directly comparing `Qwen3:8B`, `Llama 3.1:8B Instruct`, `Gemma 3:4B IT`, and `Qwen3:4B` across identical RAG faithfulness, claim-level citation, and `NOT_COVERED` abstention tasks under `FP16`/`INT8`/`INT4` remain **not established in available literature**.

---

### Deliverable 2: Literature Review Matrix

| Paper | Year | Research Objective | Method | Dataset | Main Findings | Limitations | Relevance |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Lewis et al. | 2020 | Combine parametric seq2seq generation with non-parametric dense retrieval | End-to-end RAG-Sequence & RAG-Token training with DPR + BART | Natural Questions, TriviaQA, WebQuestions, CuratedTrec, FEVER | RAG reduces factual hallucination vs. closed-book models and allows knowledge updates without retraining | Evaluated on BART-large; lacks modern instruction-tuned abstention or fine-grained citation checks | Foundational RAG architecture motivating non-parametric grounding |
| Ji et al. | 2023 | Taxonomize causes, metrics, and mitigations of NLG hallucinations | Comprehensive literature survey across NLG subfields | Multi-task NLG survey (QA, summarization, dialogue, table-to-text) | Distinguishes *intrinsic* vs. *extrinsic* (faithfulness vs. factuality) hallucinations | Predates 2024–2025 open-weight models (`Llama 3.1`, `Gemma 3`, `Qwen3`) | Establishes formal hallucination taxonomy for RQ1 |
| Huang et al. | 2025 | Survey LLM-era hallucination principles, detection, and mitigation | Systematic taxonomy across pretraining, alignment, and inference | LLM benchmarks (TruthfulQA, FActScore, HaluEval, etc.) | Alignment induces overconfidence; RAG reduces factuality errors but faithfulness remains open | Survey synthesis without unified experimental runs on 4B–8B models | Connects RLHF/DPO alignment priors to RAG unfaithfulness |
| Liu et al. | 2024 | Measure how LLMs utilize information across long input contexts | Controlled multi-document QA and key-value retrieval varying gold position | NaturalQuestions-Open (multi-doc), synthetic KV retrieval | U-shaped performance curve ("Lost in the Middle"); middle evidence is severely underutilized | Tested primarily on pre-2024 models; long-context attention variants differ | Warns against naive context stuffing in Visual RAG (RQ1/RQ3) |
| Asai et al. (Self-RAG) | 2024 | Train an LLM to retrieve adaptively and self-critique support | Reflection tokens (`IsRel`, `IsSup`, `IsUse`) with critic-guided decoding | PopQA, TriviaQA, PubHealth, ARC, Biography, ASQA | Self-critique tokens substantially improve factuality and citation precision over standard RAG | Requires specialized reflection-token fine-tuning not native to base instruct checkpoints | Demonstrates architectural benefit of explicit support verification |
| Niu et al. (RAGTruth) | 2024 | Construct fine-grained human-annotated RAG hallucination corpus | Word/span-level annotation across QA, summarization, data-to-text | 18,000 responses from GPT-4, GPT-3.5, Llama-2 (7B/13B/70B), Mistral-7B | Even strong models produce subtle contradictions and unsupported extrapolations in RAG | Evaluates older 2023 models; English-only | Highlights persistence of faithfulness hallucinations in RAG (RQ1) |
| Min et al. (FActScore) | 2023 | Evaluate fine-grained factual precision in long-form text | Decompose output into atomic facts verified against source passages | Human-annotated biographies & Wikipedia | Surface fluency hides high atomic error rates; atomic decomposition aligns well with human judgment | Evaluated on open-domain biographies rather than closed document RAG | Basis for claim-level unsupported claim rate metric |
| Chen et al. (RGB) | 2024 | Benchmark LLM noise robustness, negative rejection, integration, counterfactuals | Controlled bilingual RAG testbed with varying noise & missing-answer ratios | RGB (English & Chinese news-derived QA) | Top LLMs achieved only ~45% (EN) and ~43% (ZH) negative rejection when context lacked answers | Primarily news factoids rather than financial/multimodal PDFs | Core empirical proof that prompt-only `NOT_COVERED` is brittle (RQ3) |
| Rashkin et al. (AIS) | 2023 | Formalize human evaluation of source attribution in NLG | Two-stage Attributable to Identified Sources (AIS) annotation protocol | QReCC, CNN/DM, ToTTo | Standardized attribution definitions and exposed widespread unattributed claims | Manual human annotation is expensive and slow for CI loops | Gold-standard theoretical definition of citation support (RQ2) |
| Gao et al. (ALCE) | 2023 | Enable and automatically evaluate citation generation in LLMs | NLI-based **Citation Recall** and **Citation Precision** metrics | ASQA, QAMPARI, ELI5 | Top models lacked full citation support on ~50% of ELI5 claims and often emitted noisy citations | Relies on NLI verifier accuracy; long-form Wikipedia QA only | Defines primary automated metrics for RQ2 |
| Yue et al. (AttrScore) | 2023 | Automate attribution error classification | Prompting LLMs vs. fine-tuning compact NLI/T5 verifiers | AttrEval-GenSearch (12 domains) & simulated data | Fine-tuned smaller verifiers rival large LLMs at detecting extrapolatory vs. supported claims | Evaluated on search snippets rather than multi-page PDF chunks | Motivates pairing small RAG generators with NLI verification |
| Rajpurkar et al. (SQuAD 2.0) | 2018 | Add unanswerable questions to extractive QA evaluation | Adversarial crowd-written unanswerable questions sharing keywords | SQuAD 2.0 (150k+ questions) | F1 dropped sharply (~86% to ~66%) when models had to distinguish unanswerable queries | Extractive span-selection setup on Wikipedia | Foundational task framing for unanswerable detection (RQ3) |
| Kamath et al. | 2020 | Improve selective QA abstention under domain shift | Calibrator trained to predict QA model correctness on OOD mixtures | SQuAD + TriviaQA, NewsQA, NaturalQuestions, HotpotQA | Models are overconfident under OOD shift; external calibrators improve accuracy-coverage trade-offs | Pre-LLM extractive architectures; concept generalizes to RAG | Explains why raw token probabilities fail for `NOT_COVERED` (RQ3) |
| Chen et al. (FinQA) | 2021 | Benchmark numerical reasoning over corporate financial reports | Expert-annotated multi-step arithmetic programs over text + tables | S&P 500 earnings reports (FinQA) | LLMs struggle with multi-step arithmetic and fiscal-period tracking | Pre-2023 models evaluated; closed passage context | Demonstrates domain risks for financial RAG calculations |
| Zhu et al. (TAT-QA) | 2021 | Benchmark hybrid tabular-and-textual financial QA | Joint table + narrative text QA requiring aggregation and unit parsing | Real annual financial reports (TAT-QA) | Neglecting table layout/footnotes causes severe numerical errors | English financial reports only | Justifies multimodal/layout-aware document handling in Visual RAG |
| Zheng et al. | 2023 | Evaluate reliability of LLM-as-a-Judge | Agreement analysis vs. human preferences across MT-Bench & Chatbot Arena | MT-Bench & crowdsourced Arena votes | Strong agreement with humans, but systematic **position, verbosity, and self-enhancement biases** | General chat preferences, not strict citation entailment | Identifies judge bias risks in automated RAG evaluation |
| Dettmers et al. (LLM.int8) | 2022 | Enable zero-degradation 8-bit matrix multiplication at scale | Vector-wise quantization with FP16 outlier decomposition | OPT-175B, BLOOM-176B on zero-shot benchmarks | Above ~6.7B params, outlier activations break naive INT8 unless isolated in FP16 | Adds runtime decomposition overhead; focuses on ≥ 6.7B scale | Explains INT8 numerical stability mechanics (RQ4) |
| Frantar et al. (GPTQ) | 2023 | One-shot 3–4 bit PTQ for large generative transformers | Layer-wise approximate Hessian (OBQ) weight reconstruction | OPT, BLOOM on WikiText2, PTB, C4 | Compresses models to 3–4 bits with minimal perplexity rise | Calibration-set reconstruction can slightly overfit distribution | Baseline 4-bit PTQ method for GPU deployment (RQ4) |
| Xiao et al. (SmoothQuant) | 2023 | Enable training-free W8A8 quantization for LLMs | Offline per-channel smoothing migrating activation variance to weights | OPT, BLOOM, GLM-130B | Enables fast INT8 matrix multiplication without accuracy collapse | Less aggressive compression than 4-bit weight-only methods | Clarifies INT8 weight-and-activation trade-offs (RQ4) |
| Lin et al. (AWQ) | 2024 | Preserve reasoning/multimodal quality under 4-bit PTQ | Activation-aware per-channel scaling protecting top ~1% salient weights | LLaMA, Vicuna, LLaVA (math, coding, VLM) | Protects generalization without backprop/calibration overfitting; >3× edge kernel speedup | Weight-only 4-bit; requires GPU kernels (e.g., vLLM Marlin) for peak speedup | Strong candidate 4-bit server format (RQ4) |
| Hooper et al. (KVQuant) | 2024 | Compress KV-cache memory for long-context inference | Per-channel key quantization, pre-RoPE scaling, non-uniform sensitivity-weighted | Llama / Mistral long-context perplexity & passkey | Enables sub-4-bit KV cache with minimal accuracy loss at long sequences | Requires specialized kernel integration | Directly informs long-context RAG memory budgeting (RQ4) |
| Jin et al. | 2024 | Evaluate quantization strategies across knowledge, alignment, efficiency | Systematic benchmark suite across 10 tasks and multiple PTQ bit-widths | MMLU, GSM8K, HumanEval, alignment/truthfulness suites | 4-bit retains near-FP16 general knowledge; larger quantized models beat smaller FP16; memory ≠ automatic speedup | Evaluated largely on English/Chinese; pre-Qwen3/Gemma3 | Establishes scale-vs-precision hypothesis (8B INT4 vs 4B FP16) |
| Marchisio et al. | 2024 | Measure quantization effects on multilingual and reasoning tasks | Automated + human evaluation across Latin and non-Latin languages | Multilingual QA, summarization, MGSM math | Automated metrics mask human-perceived drops (1.7% vs. 16.0% in Japanese); non-Latin scripts and math degrade fastest | Tested on Aya/Command-R families rather than Qwen3/Gemma 3 | Crucial warning for Khmer + financial math under 4-bit quantization |

---

## 5. Comparative Analysis of Selected Models

A critical methodological precaution applies to local deployment tags (e.g., Ollama tags `qwen3:8b`, `llama3.1:8b`, `gemma3:4b`, `qwen3:4b`): **runtime registry tags frequently alias default quantization builds (such as `Q4_K_M`) and may lag behind or conflate upstream Hugging Face checkpoint revisions.** Consequently, checkpoint identity must be verified against official technical reports and model repositories.

### 5.1 Qwen3:8B (`Qwen/Qwen3-8B`)
* **Developer & Release:** Alibaba Qwen Team (May 2025; arXiv:2505.09388) (Qwen Team, 2025).
* **Architecture:** Dense causal decoder-only Transformer with **36 layers**, hidden size **4,096**, **32 query heads and 8 key-value heads** (Grouped-Query Attention [GQA], 4:1 ratio), and vocabulary size **151,936**.
* **Context Handling:** Native pretraining/long-context sequence length of **32,768 tokens**, extendable to **131,072 tokens (128K)** via YaRN RoPE scaling.
* **Training Methodology:** Pretrained on 36 trillion tokens. Post-training employs a unified framework fusing **thinking mode** (chain-of-thought reasoning via `<think>` traces) and **non-thinking mode** (direct response) with an adjustable thinking budget; smaller dense checkpoints (`4B`, `8B`) leverage distillation and on-policy learning from larger teacher checkpoints (`Qwen3-32B` / `Qwen3-235B-A22B`) rather than running full four-stage RL from scratch (Qwen Team, 2025).
* **Languages & Modalities:** Text-only modality; supports **119 languages and dialects** (including English and Khmer).
* **Licensing:** **Apache 2.0** (permissive commercial and on-premise enterprise use).
* **Published Strengths & Grounding Risk:** Strong general reasoning and multilingual coverage per technical report; however, in RAG pipelines, leaving thinking mode enabled increases latency and risks ungrounded intermediate reasoning drift unless constrained to non-thinking direct extraction. Direct comparative RAG citation and `NOT_COVERED` benchmarks against Llama 3.1 8B or Gemma 3 4B are not established in available literature.

### 5.2 Llama 3.1:8B Instruct (`meta-llama/Llama-3.1-8B-Instruct`)
* **Developer & Release:** Meta AI (July 2024; arXiv:2407.21783) (Grattafiori et al., 2024).
* **Architecture:** Dense decoder-only Transformer (~8.03B parameters) with **32 layers**, hidden size **4,096**, **32 query heads and 8 key-value heads** (GQA, 4:1 ratio), SwiGLU FFN intermediate size **14,336**, and vocabulary size **128,256**.
* **Context Handling:** Upgraded from Llama 3.0's 8K window to **128,000 tokens** via progressive RoPE base-frequency scaling.
* **Training Methodology:** Multi-stage post-training combining **SFT** on curated human/synthetic data with iterative preference alignment (**RLHF / rejection sampling / DPO**) optimizing helpfulness, safety, and tool/instruction adherence (Grattafiori et al., 2024).
* **Languages & Modalities:** Text-only modality; **8 officially supported languages** (English, German, French, Italian, Portuguese, Hindi, Spanish, Thai)—notably excluding Khmer from official support despite broader multilingual pretraining token presence.
* **Licensing:** **Llama 3.1 Community License** (custom commercial license requiring attribution and imposing restrictions above 700M monthly active users).
* **Published Strengths & Grounding Risk:** Mature ecosystem support across GPTQ, AWQ, GGUF, and vLLM. However, older pretraining corpus and narrower official Southeast Asian script support may increase token fertility and cross-lingual fragility on Khmer financial reports relative to 119-language models.

### 5.3 Gemma 3:4B IT (`google/gemma-3-4b-it`)
* **Developer & Release:** Google DeepMind (March 2025; arXiv:2503.19786) (Gemma Team, 2025).
* **Architecture:** Multimodal dense Transformer (~4B parameters) with **34 layers**, hidden size **2,560**, **16 query heads and 4 key-value heads** (GQA), **QK-norm** replacing soft-capping, and an interleaved **5:1 local-to-global hybrid attention** layout (5 local sliding-window layers clamped at **1,024 tokens** per 1 global attention layer) to sharply curb long-context KV-cache memory explosion.
* **Multimodality:** Natively integrates a frozen **SigLIP** vision encoder processing $896 \times 896$ crops via a **Pan & Scan (P&S)** strategy for arbitrary aspect ratios, compressed into **256 soft tokens** per image/crop (Gemma Team, 2025).
* **Context Handling:** **128,000 tokens** native context window.
* **Training Methodology:** Trained via knowledge distillation from larger teacher distributions followed by post-training instruction tuning (`-it`). Uniquely, Google DeepMind also released official **QAT checkpoints** (~5,000 fine-tuning steps) optimized for per-channel/per-block `int4` and `FP8` inference (Gemma Team, 2025).
* **Languages & Licensing:** Supports **140+ languages** via a Gemini-derived tokenizer; governed by the custom **Gemma Terms of Use** (source-available with usage restrictions rather than OSI-approved Apache 2.0).
* **Published Strengths & Grounding Risk:** Exceptional parameter efficiency (reported competitive with Gemma 2 27B-IT on general benchmarks) and native image/document input—uniquely valuable for Visual RAG table/chart inspection—though QAT vs. PTQ effects specifically on strict `[chunk-id]` citation and `NOT_COVERED` abstention remain untested in peer-reviewed RAG benchmarks.

### 5.4 Qwen3:4B (`Qwen/Qwen3-4B` vs. `Qwen/Qwen3-4B-Instruct-2507`)
* **Developer & Release:** Alibaba Qwen Team — **critical version distinction required**:
  1. **Original Checkpoint (`Qwen/Qwen3-4B`, May 2025):** 36 layers, hidden size **2,560**, **32 query heads / 8 KV heads** (GQA), vocab **151,936**, native context **32,768 tokens** (131,072 via YaRN), hybrid thinking/non-thinking unified architecture (Qwen Team, 2025).
  2. **Updated Snapshot Variant (`Qwen/Qwen3-4B-Instruct-2507`, July 2025):** Dedicated post-trained **non-thinking** instruction release expanding native context length to **262,144 tokens (256K)** and strengthening direct dialogue, long-tail multilingual knowledge, and instruction adherence without `<think>` overhead (distinct from its sibling `Qwen3-4B-Thinking-2507`).
* **Implication for Local Deployment:** Pulling `qwen3:4b` in Ollama without checking the exact manifest digest risks conflating the May 2025 hybrid model (32K native, thinking enabled by default) with the July 2025 `-2507` non-thinking 256K variant—potentially skewing latency, context utilization, and abstention behavior in reproducible experiments.
* **Languages & Licensing:** Text-only; **119 languages** (including Khmer); **Apache 2.0** license.

---

### Deliverable 3: Model Comparison Matrix

| Comparison Dimension | `Qwen3:8B` (`Qwen/Qwen3-8B`) | `Llama 3.1:8B Instruct` (`meta-llama/Llama-3.1-8B-Instruct`) | `Gemma 3:4B IT` (`google/gemma-3-4b-it`) | `Qwen3:4B` (`Qwen3-4B` / `Qwen3-4B-Instruct-2507`) |
| :--- | :--- | :--- | :--- | :--- |
| **Architecture** | Dense decoder; 36 layers, $H=4096$, 32Q/8KV GQA, vocab 151,936 | Dense decoder (~8.03B); 32 layers, $H=4096$, 32Q/8KV GQA, SwiGLU 14,336, vocab 128,256 | Dense multimodal decoder; 34 layers, $H=2560$, 16Q/4KV GQA, 5:1 local-global attention, frozen SigLIP | Dense decoder; 36 layers, $H=2560$, 32Q/8KV GQA, vocab 151,936 |
| **Instruction Tuning** | Teacher-distilled + on-policy post-training; unified thinking/non-thinking | SFT + iterative RLHF / rejection sampling / DPO | Knowledge distillation + post-training (`-it`); optional ~5K-step QAT | May 2025: unified hybrid; `-2507`: dedicated non-thinking instruction post-training |
| **Context Handling** | 32,768 native (131,072 via YaRN) | 128,000 tokens (RoPE scaled) | 128,000 tokens (5:1 local 1024-tok sliding window reduces KV cache) | May 2025: 32,768 (131,072 YaRN); `-2507`: **262,144** native |
| **Language Support** | **119 languages** & dialects (incl. Khmer) | **8 official languages** (EN, DE, FR, IT, PT, HI, ES, TH; excludes Khmer officially) | **140+ languages** (Gemini-derived tokenizer) | **119 languages** & dialects (incl. Khmer) |
| **Hallucination** | *Not established in available literature* (relative to peers on RAGTruth/RGB) | *Not established in available literature* (for 3.1-8B specifically on RAGTruth; Llama-2 7B/13B studied in Niu et al., 2024) | *Not established in available literature* | *Not established in available literature* |
| **Evidence Grounding** | *Not established in available literature* (no controlled 4-way benchmark) | *Not established in available literature* | *Not established in available literature* | *Not established in available literature* |
| **Citation Generation** | *Not established in available literature* | *Not established in available literature* | *Not established in available literature* | *Not established in available literature* |
| **Abstention (`NOT_COVERED`)** | *Not established in available literature* | *Not established in available literature* | *Not established in available literature* | *Not established in available literature* |
| **Quantization** | Compatible with GGUF/AWQ/GPTQ; model-specific RAG degradation *not established in available literature* | Widely supported (GGUF/AWQ/GPTQ); general 4-bit viability shown in Jin et al. (2024) | Official **QAT** `int4` & `FP8` checkpoints (~3× memory drop near BF16 quality; Gemma Team, 2025) | Compatible with GGUF/AWQ/GPTQ; model-specific RAG degradation *not established in available literature* |
| **Efficiency (Local Memory)** | ~16 GB (BF16) / ~5.2 GB (`Q4_K_M`); standard GQA KV-cache | ~16 GB (BF16) / ~4.9 GB (`Q4_K_M`); standard 4:1 GQA KV-cache | ~8 GB (BF16) / ~3.3 GB (`Q4_K_M`); **lowest long-context KV cache** (5:1 sliding window) | ~8 GB (BF16) / ~2.5 GB (`Q4_K_M`); lowest parameter footprint |
| **Multimodality** | Text-only | Text-only | **Multimodal** (Text + Image via SigLIP 896×896 Pan & Scan → 256 soft tokens) | Text-only |
| **Deployment & License** | **Apache 2.0**; ideal for ≥ 12 GB VRAM servers | **Llama 3.1 Community License**; fits ≥ 8–12 GB VRAM | **Gemma Terms of Use**; fits 4–8 GB VRAM laptops; supports visual crops | **Apache 2.0**; fits 4 GB VRAM / 16 GB RAM CPU laptops |

#### Synthesis and Testable Hypotheses
Because controlled head-to-head evidence on identical grounded QA testbeds is absent, no model can be declared empirically superior from published reports alone. However, the architectural evidence yields three testable hypotheses for future experimentation:
* **H1 (Scale vs. Precision Trade-off):** Consistent with Jin et al. (2024), an 8B model quantized to 4-bit (`Qwen3:8B` or `Llama 3.1:8B` in `Q4_K_M`/`AWQ`) will achieve higher citation recall and numerical reasoning accuracy than an unquantized or 4-bit 4B model at comparable ~5–8 GB memory budgets.
* **H2 (QAT vs. PTQ at 4B):** `Gemma 3:4B IT` QAT-int4 will exhibit lower degradation on `NOT_COVERED` abstention and citation precision relative to its BF16 baseline than standard post-training `Q4_K_M` applied to `Qwen3:4B`.
* **H3 (Multilingual Script Resilience):** On Khmer and cross-lingual English/Khmer RAG queries under 4-bit quantization, `Qwen3:8B`/`4B` and `Gemma 3:4B IT` will exhibit lower token fertility and less quality collapse than `Llama 3.1:8B Instruct`, though all models require human validation per Marchisio et al. (2024).

---

## 6. Evaluation Framework and Proposed Experiments

### 6.1 Mathematical Definition of Metrics and Biases

Let a test dataset contain $N$ queries partitioned into answerable queries $\mathcal{Q}_{\text{ans}}$ and unanswerable queries $\mathcal{Q}_{\text{unans}}$. Let $Y_i$ denote the model output decomposed into atomic claims $\{c_{i,1}, \dots, c_{i,m_i}\}$ (Min et al., 2023), $\mathcal{C}_k(q_i)$ the set of retrieved chunk IDs supplied in the prompt, and $\hat{S}(c_{i,j}) \subseteq \mathcal{C}_{\text{emitted}}$ the chunk IDs cited for claim $c_{i,j}$.

#### RQ1 — Hallucination Suppression
* **Unsupported Claim Rate (UCR):**
  $$\text{UCR} = \frac{\sum_{i \in \mathcal{Q}_{\text{ans}}} \sum_{j=1}^{m_i} \mathbb{I}[\neg \text{Entails}(\mathcal{C}_k(q_i), c_{i,j})]}{\sum_{i \in \mathcal{Q}_{\text{ans}}} m_i}$$
* **Faithfulness:** $1 - \text{UCR}$ (fraction of generated claims entailed by the supplied context).
* **Answer Correctness & Factual Consistency:** Exact/numerical match against ground-truth answers (checking value, currency, unit, and reporting period for financial items) combined with NLI entailment consistency.
* *Metric Limitations:* Atomic decomposition introduces granularity ambiguity (Min et al., 2023), and automated LLM-as-a-Judge faithfulness scoring exhibits position, verbosity, and self-enhancement biases (Zheng et al., 2023).

#### RQ2 — Citation Enforcement
Following Gao et al. (2023):
* **Citation Validity Rate (CVR)** (metadata existence check):
  $$\text{CVR} = \frac{|\mathcal{C}_{\text{emitted}} \cap \mathcal{C}_k(q_i)|}{|\mathcal{C}_{\text{emitted}}|}$$
* **Citation Recall (Claim-level Support):**
  $$\text{CitRec} = \frac{\sum_{j=1}^{m_i} \mathbb{I}[\hat{S}(c_{i,j}) \neq \emptyset \;\land\; \hat{S}(c_{i,j}) \subseteq \mathcal{C}_k(q_i) \;\land\; \text{Entails}(\hat{S}(c_{i,j}), c_{i,j})]}{m_i}$$
* **Citation Precision:**
  $$\text{CitPrec} = \frac{\sum_{j=1}^{m_i} \sum_{s \in \hat{S}(c_{i,j})} \mathbb{I}[s \in \mathcal{C}_k(q_i) \;\land\; \text{SupportsOrNeeded}(s, \hat{S}(c_{i,j}), c_{i,j})]}{\sum_{j=1}^{m_i} |\hat{S}(c_{i,j})|}$$
* *Metric Limitations:* CVR only verifies that an ID exists, not semantic support; NLI verifiers used in CitRec/CitPrec struggle with multi-step arithmetic inference over financial tables.

#### RQ3 — `NOT_COVERED` Detection
Let $\text{Abstain}(Y_i) = \mathbb{I}[Y_i = \texttt{NOT\_COVERED}]$. Treating unanswerable detection as positive class:
* **Abstention Precision:** $\text{AbsPrec} = \frac{\text{TP}}{\text{TP} + \text{FP}}$, where $\text{TP} = |\{i \in \mathcal{Q}_{\text{unans}} : \text{Abstain}(Y_i)\}|$ and $\text{FP} = |\{i \in \mathcal{Q}_{\text{ans}} : \text{Abstain}(Y_i)\}|$.
* **Abstention Recall (Unanswerable Detection Accuracy):** $\text{AbsRec} = \frac{\text{TP}}{|\mathcal{Q}_{\text{unans}}|}$.
* **False Abstention Rate (FAR):** $\text{FAR} = \frac{\text{FP}}{|\mathcal{Q}_{\text{ans}}|}$.
* *Metric Limitations:* Class imbalance between answerable and unanswerable queries can distort precision; partial-evidence questions require an explicit rubric defining whether partial answers or `NOT_COVERED` is expected.

#### RQ4 — Quantization and Efficiency
* **Peak RAM / VRAM Usage (GB):** Maximum resident memory across model loading and maximum context prefill.
* **Model Weight Size (GB):** On-disk footprint of quantized weights.
* **Average Inference Latency & TTFT (s):** Time to first token and total end-to-end generation time.
* **Tokens per Second ($\text{tok/s}$):** Output decoding throughput excluding prompt prefill.
* **Relative Quality Degradation ($\Delta_Q$):** $\Delta_Q = M_{\text{BF16}} - M_{Q}$ for any quality metric $M \in \{\text{Faithfulness}, \text{CitRec}, \text{AbsRec}\}$.
* *Metric Limitations:* Latency and $\text{tok/s}$ are tightly coupled to inference engine kernels (Ollama `llama.cpp` vs. vLLM Marlin/TensorRT-LLM) and CPU/GPU offloading ratios (Jin et al., 2024).

---

### Deliverable 5: Proposed Experimental Framework

#### A. Controlled Model Comparison Protocol
Evaluate all four models (`Qwen3-8B`, `Llama-3.1-8B-Instruct`, `Gemma-3-4B-IT`, and both `Qwen3-4B` + `Qwen3-4B-Instruct-2507`) under identical inputs:
* **Dataset:** Domain-grounded corpus combining financial text/tables (adapted from **FinQA** / **TAT-QA** and bilingual English/Khmer PDFs) plus adversarial unanswerable slices modeled after **RGB** / **SQuAD 2.0**.
* **Prompt Equivalence:** Identical system rules enforcing chunk-ID citation (`[chunk-id]`), data/instruction separation, and exact `NOT_COVERED` emission, adapted solely to each checkpoint's official chat template.
* **Inference Controls:** Greedy/deterministic decoding (`temperature = 0.0`, `top_p = 1.0`), fixed `num_ctx` (e.g., `8192`), and explicit control of Qwen3 thinking vs. non-thinking modes as separate experimental conditions.

#### B. Question Categories
1. **Directly Answerable:** Single-chunk factual or numerical extraction.
2. **Multi-Evidence:** Synthesis or arithmetic across $\ge 2$ chunks (testing calculation faithfulness and context integration).
3. **Unanswerable:** Topic-adjacent queries absent from the corpus (testing `NOT_COVERED` recall).
4. **Partially Answerable:** Queries where one sub-clause is supported and another is missing (testing partial abstention vs. extrapolation).
5. **Ambiguous / Indirect Injection:** Queries containing fiscal-year ambiguity or embedded prompt-injection strings inside PDF text.

#### C. Quantization Matrix
For each model, evaluate three matched precision tiers and record exact backend formats:
1. **Reference Baseline:** `BF16` / `FP16` (unquantized Hugging Face / vLLM weights).
2. **8-Bit:** `INT8` (`W8A8` SmoothQuant or `GGUF Q8_0`).
3. **4-Bit:** `INT4` via `GGUF Q4_K_M` (local Ollama/llama.cpp), `AWQ` (vLLM server), `GPTQ`, and Google's official `QAT-int4` specifically for `Gemma 3:4B IT`. Evaluate KV-cache at `FP16` vs. `Q8_0` (Hooper et al., 2024).

#### D. Generator-Only vs. End-to-End Pipeline Isolation
* **Generator-Only Track (Oracle Evidence):** Supply gold annotated chunks directly to the LLM (`with` and `without` 3–4 distractor chunks to test noise robustness). Isolates pure generation faithfulness, citation recall, and `NOT_COVERED` adherence.
* **End-to-End RAG Track:** Run full hybrid retrieval (`BGE-M3` dense + BM25 + RRF + `bge-reranker-v2-m3`) with `MIN_RELEVANCE_SCORE` gating. Comparing the two tracks partitions system errors cleanly into **retrieval failures** (present in corpus, absent in $\mathcal{C}_k$) versus **generator failures** (present in $\mathcal{C}_k$, misstated or falsely abstained).

#### E. Statistical Reliability
* Execute $R \ge 3$ evaluation runs across prompt paraphrases (and non-zero temperature sensitivity checks) to quantify variance.
* Report **95% bootstrap confidence intervals** for all metrics.
* Use **McNemar's test** for paired binary outcomes (`NOT_COVERED` accuracy, exact numerical match) and **paired Wilcoxon signed-rank tests** for continuous claim-level citation recall/precision, supplemented by stratified **human verification** on non-English (Khmer) outputs to prevent automated metric blind spots (Marchisio et al., 2024; Zheng et al., 2023).

---

## 7. Research Gaps and Discussion

### Deliverable 4: Research Gap Matrix

| # | Research Gap | What Existing Research Addresses | What Remains Insufficiently Investigated | Why It Matters | How a Future Experiment Investigates It |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **G1** | **Controlled 4-Way Model Benchmark on Grounded QA** | Technical reports publish general MMLU/GSM8K/coding scores for Qwen3, Llama 3.1, and Gemma 3. | Direct head-to-head evaluation on strict RAG faithfulness, `[chunk-id]` citation, and `NOT_COVERED` abstention under identical prompts. | General benchmark rank does not predict RAG rule compliance or refusal calibration. | Run the controlled Generator-Only Track (§6) across all 4 models on identical financial/RAG splits. |
| **G2** | **Citation Formatting vs. Semantic Citation Correctness** | ALCE and AttrScore define NLI-based citation precision/recall on Wikipedia QA. | How 4B–8B local models behave when forced to cite *only* opaque chunk IDs over dense financial tables/footnotes. | Valid chunk IDs can still be attached to misread numbers or wrong fiscal periods ("citation bluffing"). | Compute both CVR (syntax/ID validity) and human/NLI-verified CitRec/CitPrec on TAT-QA/FinQA subsets. |
| **G3** | **Model Size Effects on `NOT_COVERED` Calibration** | RGB demonstrates poor negative rejection (~45% EN) across large/medium models; SQuAD 2.0/Kamath study OOD abstention. | Whether scaling 4B → 8B within the same family (`Qwen3:4B` vs. `8B`) systematically reduces false abstention or improves unanswerable rejection. | Helps determine if 4B laptop models are safe enough or require stricter reranker thresholds. | Compare `AbsPrec`, `AbsRec`, and `FAR` between `Qwen3:4B` and `Qwen3:8B` across varying reranker thresholds. |
| **G4** | **Thinking Mode vs. Non-Thinking Mode in Grounded RAG** | Qwen3 introduces unified thinking/non-thinking budgets (`Qwen3-4B` vs. `Qwen3-4B-Instruct-2507`). | Whether `<think>` reasoning tokens improve multi-chunk arithmetic grounding or introduce parametric leakage/latency penalties. | Uncontrolled thinking traces may hallucinate assumptions or violate latency SLAs in live RAG. | A/B test `Qwen3` with thinking `ON` vs. `OFF` (and `-2507`) measuring UCR, numerical accuracy, and TTFT. |
| **G5** | **Quantization Impact on Claim-Level Citation & Abstention** | Jin et al. (2024) test perplexity/general tasks; Marchisio et al. (2024) test multilingual/math PTQ; Gemma 3 tests QAT on general suites. | Whether `INT4` (`Q4_K_M`, `AWQ`, `GPTQ`, `QAT`) selectively degrades `[chunk-id]` grounding or triggers confidence miscalibration on `NOT_COVERED`. | Production servers and laptops rely on 4-bit weights; hidden citation/abstention drift compromises auditability. | Measure $\Delta_Q$ across `BF16 → INT8 → INT4` specifically for UCR, CitPrec/CitRec, and `AbsRec`. |
| **G6** | **Multilingual & Khmer Document Grounding** | Qwen3 (119 langs) and Gemma 3 (140+ langs) expand multilingual pretraining; Marchisio et al. show non-Latin PTQ vulnerability. | Empirical grounding, citation, and cross-lingual (EN↔KM) QA accuracy on real Khmer financial PDFs under 4-bit quantization. | Prototype 2 requires bilingual English/Khmer QA; automated English metrics hide non-Latin degradation. | Construct a human-annotated Khmer/English parallel financial QA slice and conduct human AIS + numerical verification across precisions. |
| **G7** | **Multimodal Evidence Grounding for Visual PDFs** | Gemma 3 4B-IT natively embeds SigLIP (Pan & Scan); separate VLM+LLM pipelines pair `Qwen2.5-VL` with `Qwen3`. | Trade-offs between a single native multimodal 4B model (`Gemma 3:4B IT`) vs. a two-stage VLM crop + text LLM pipeline (`Qwen3`) on charts, scanned tables, and diagrams. | Visual RAG depends on extracting exact figures from non-textual layouts without hallucinating chart labels. | Benchmark `Gemma 3:4B IT` directly on page/table images against OCR/Docling + `Qwen3:4B/8B` on TAT-QA/chart queries. |
| **G8** | **Separating Retrieval Failure from Missing Information** | End-to-end RAG benchmarks often conflate retriever misses with generator errors. | Principled threshold calibration linking cross-encoder scores (`MIN_RELEVANCE_SCORE`) to generator `NOT_COVERED` probabilities. | Mistaking retrieval failure for missing document info hides indexing/OCR bugs in scanned PDFs. | Contrast Generator-Only vs. End-to-End tracks to decompose `NOT_COVERED` events into retriever FN vs. generator TP/FP. |

---

## 8. Conclusion

### 8.1 Summary of Findings and Answers to Research Questions

Synthesizing peer-reviewed RAG literature and verified model documentation yields rigorous, bounded answers to the four research questions:

* **RQ1 (Hallucination Suppression):** Instruction-tuned open-weight LLMs do not reliably suppress faithfulness hallucinations through prompting alone. Alignment induces a helpfulness prior that conflicts with strict context adherence (Niu et al., 2024; Huang et al., 2025), while long contexts suffer positional attention decay (Liu et al., 2024) and financial tables induce arithmetic/period drift (Chen et al., 2021; Zhu et al., 2021).
* **RQ2 (Evidence-Only Citation Enforcement):** Generating inline citation markers is distinct from semantic entailment. Because LLMs frequently miss supporting citations or emit unsupported references (Gao et al., 2023; Yue et al., 2023), reliable Visual RAG architectures must restrict models to opaque chunk IDs verified deterministically against retrieved database metadata—supplemented by NLI entailment verification where required.
* **RQ3 (`NOT_COVERED` Detection and Abstention):** Standard LLMs perform poorly at negative rejection when retrieved context lacks the answer (e.g., ~45% English rejection in RGB; Chen et al., 2024) and suffer overconfidence under domain shift (Kamath et al., 2020). Reliable `NOT_COVERED` behavior requires a hybrid defense: upstream retrieval/reranker thresholding paired with strict generation abstention rules and error-source decomposition.
* **RQ4 (Quantization Trade-offs):** General 4-bit quantization (`AWQ`, `GPTQ`, `Q4_K_M`) preserves broad English knowledge well and enables 4B–8B deployment on 4–12 GB hardware (Lin et al., 2024; Jin et al., 2024). However, multi-step numerical reasoning and non-Latin multilingual scripts suffer disproportionate degradation that automated benchmarks often mask (Marchisio et al., 2024).

### 8.2 Practical Implications and Future Directions

Across the four candidate models, **`Qwen3:8B`**, **`Llama 3.1:8B Instruct`**, **`Gemma 3:4B IT`**, and **`Qwen3:4B`** (distinguishing the May 2025 base from the `-2507` 256K non-thinking release) offer complementary architectural strengths: Qwen3 provides Apache 2.0 licensing and 119-language coverage including Khmer; Gemma 3 4B-IT provides native SigLIP multimodality, 5:1 sliding-window KV-cache efficiency, and official QAT `int4` checkpoints; and Llama 3.1 8B provides a mature 8B English baseline despite lacking official Khmer support. **Crucially, because direct comparative evidence on grounded RAG citation and `NOT_COVERED` abstention is not established in available literature, no model can yet be declared empirically superior.** Implementing the controlled Generator-Only and End-to-End experimental framework proposed in Section 6—evaluating exact precision tiers (`BF16`, `INT8`, `INT4`), thinking modes, and bilingual English/Khmer financial PDFs—represents the immediate empirical priority for validating a production Visual RAG Document Assistant.

---

## References

Asai, A., Wu, Z., Wang, Y., Sil, A., & Hajishirzi, H. (2024). Self-RAG: Learning to retrieve, generate, and critique through self-reflection. *Proceedings of the Twelfth International Conference on Learning Representations (ICLR 2024)*. https://arxiv.org/abs/2310.11511

Chen, J., Lin, H., Han, X., & Sun, L. (2024). Benchmarking large language models in retrieval-augmented generation. *Proceedings of the AAAI Conference on Artificial Intelligence*, 38(16), 17754–17762. https://arxiv.org/abs/2309.01431

Chen, Z., Chen, W., Smiley, C., Shah, S., Borova, I., Langdon, D., Moussa, R., Beane, M., Huang, T.-H., Routledge, B., & Wang, W. Y. (2021). FinQA: A dataset of numerical reasoning over financial data. *Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing (EMNLP 2021)*, 3697–3711. https://aclanthology.org/2021.emnlp-main.300/

Dettmers, T., Lewis, M., Belkada, Y., & Zettlemoyer, L. (2022). LLM.int8(): 8-bit matrix multiplication for transformers at scale. *Advances in Neural Information Processing Systems (NeurIPS 2022)*, 35. https://arxiv.org/abs/2208.07339

Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023). GPTQ: Accurate post-training quantization for generative pre-trained transformers. *Proceedings of the Eleventh International Conference on Learning Representations (ICLR 2023)*. https://arxiv.org/abs/2210.17323

Gao, T., Yen, H., Yu, J., & Chen, D. (2023). Enabling large language models to generate text with citations. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP 2023)*, 6465–6488. https://arxiv.org/abs/2305.14627

Gemma Team. (2025). *Gemma 3 technical report*. Google DeepMind. https://arxiv.org/abs/2503.19786

Grattafiori, A., Dubey, A., Jauhri, A., Pandey, A., Kadian, A., Al-Dahle, A., Letman, A., Mathur, A., Schelten, A., Vaughan, A., et al. (2024). *The Llama 3 herd of models*. Meta AI. https://arxiv.org/abs/2407.21783

Hooper, C., Kim, S., Mohammadzadeh, H., Mahoney, M. W., Shao, Y. S., Keutzer, K., & Gholami, A. (2024). KVQuant: Towards 10 million context length LLM inference with KV cache quantization. *Advances in Neural Information Processing Systems (NeurIPS 2024)*. https://arxiv.org/abs/2401.18079

Huang, L., Yu, W., Ma, W., Zhong, W., Feng, Z., Wang, H., Chen, Q., Peng, W., Feng, X., Qin, B., & Liu, T. (2025). A survey on hallucination in large language models: Principles, taxonomy, challenges, and open questions. *ACM Transactions on Information Systems (TOIS)*, 43(2), Article 43. https://arxiv.org/abs/2311.05232

Ji, Z., Lee, N., Frieske, R., Yu, T., Su, D., Xu, Y., Ishii, E., Bang, Y. J., Chen, D., Dai, W., Madotto, A., & Fung, P. (2023). Survey of hallucination in natural language generation. *ACM Computing Surveys*, 55(12), Article 248. https://doi.org/10.1145/3571730

Jin, R., Du, J., Huang, W., Liu, W., Luan, J., Wang, B., & Xiong, D. (2024). A comprehensive evaluation of quantization strategies for large language models. *Findings of the Association for Computational Linguistics: ACL 2024*. https://arxiv.org/abs/2402.16775

Kamath, A., Jia, R., & Liang, P. (2020). Selective question answering under domain shift. *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL 2020)*, 5684–5696. https://arxiv.org/abs/2006.09462

Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., Lewis, M., Yih, W., Rocktäschel, T., Riedel, S., & Kiela, D. (2020). Retrieval-augmented generation for knowledge-intensive NLP tasks. *Advances in Neural Information Processing Systems (NeurIPS 2020)*, 33, 9459–9474. https://arxiv.org/abs/2005.11401

Lin, J., Tang, J., Tang, H., Yang, S., Chen, W.-M., Wang, W.-C., Xiao, G., Dang, X., Gan, C., & Han, S. (2024). AWQ: Activation-aware weight quantization for on-device LLM compression and acceleration. *Proceedings of Machine Learning and Systems (MLSys 2024)*. https://arxiv.org/abs/2306.00978

Liu, N. F., Lin, K., Hewitt, J., Paranjape, A., Bevilacqua, M., Petroni, F., & Liang, P. (2024). Lost in the middle: How language models use long contexts. *Transactions of the Association for Computational Linguistics (TACL)*, 12, 157–173. https://arxiv.org/abs/2307.03172

Marchisio, K., Dash, S., Chen, H., Aumiller, D., Üstün, A., Hooker, S., & Ruder, S. (2024). How does quantization affect multilingual LLMs? *Findings of the Association for Computational Linguistics: EMNLP 2024*. https://arxiv.org/abs/2407.03211

Min, S., Krishna, K., Lyu, X., Lewis, M., Yih, W., Koh, P. W., Iyyer, M., Zettlemoyer, L., & Hajishirzi, H. (2023). FActScore: Fine-grained atomic evaluation of factual precision in long form text generation. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP 2023)*, 12076–12100. https://arxiv.org/abs/2305.14251

Niu, C., Wu, Y., Zhu, J., Xu, S., Shum, K., Zhong, R., Song, J., & Zhang, T. (2024). RAGTruth: A hallucination corpus for developing trustworthy retrieval-augmented language models. *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL 2024)*. https://arxiv.org/abs/2401.00396

Ouyang, L., Wu, J., Jiang, X., Almeida, D., Wainwright, C. L., Mishkin, P., Zhang, C., Agarwal, S., Slama, K., Ray, A., Schulman, J., Hilton, J., Kelton, F., Miller, L., Simens, M., Askell, A., Welinder, P., Christiano, P., Leike, J., & Lowe, R. (2022). Training language models to follow instructions with human feedback. *Advances in Neural Information Processing Systems (NeurIPS 2022)*, 35, 27730–27744. https://arxiv.org/abs/2203.02155

Qwen Team. (2025). *Qwen3 technical report*. Alibaba Group. https://arxiv.org/abs/2505.09388

Rajpurkar, P., Jia, R., & Liang, P. (2018). Know what you don't know: Unanswerable questions for SQuAD. *Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics (ACL 2018)*, 784–789. https://arxiv.org/abs/1806.03822

Rashkin, H., Nikolaev, V., Lamm, M., Aroyo, L., Collins, M., Das, D., Petrov, S., Tomar, G. S., Turc, I., & Reitter, D. (2023). Measuring attribution in natural language generation models. *Computational Linguistics*, 49(4), 777–840. https://arxiv.org/abs/2112.12870

Xiao, G., Lin, J., Seznec, M., Wu, H., Demouth, J., & Han, S. (2023). SmoothQuant: Accurate and efficient post-training quantization for large language models. *Proceedings of the 40th International Conference on Machine Learning (ICML 2023)*. https://arxiv.org/abs/2211.10438

Yue, X., Wang, B., Chen, Z., Zhang, K., Su, Y., & Sun, H. (2023). Automatic evaluation of attribution by large language models. *Findings of the Association for Computational Linguistics: EMNLP 2023*, 4615–4635. https://arxiv.org/abs/2305.06311

Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. *Advances in Neural Information Processing Systems (NeurIPS 2023)*, 36. https://arxiv.org/abs/2306.05685

Zhu, F., Lei, W., Huang, Y., Wang, C., Zhang, S., Lv, J., Feng, F., & Chua, T.-S. (2021). TAT-QA: A question answering benchmark on a hybrid of tabular and textual content in finance. *Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (ACL-IJCNLP 2021)*, 3277–3287. https://aclanthology.org/2021.acl-long.254/
