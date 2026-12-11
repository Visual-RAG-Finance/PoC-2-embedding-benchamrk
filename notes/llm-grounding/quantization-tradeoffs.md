# Note: Quantization & Local Inference Trade-offs

**Related Task:** [SCRUM-190](https://visual-rag.atlassian.net/browse/SCRUM-190)  
**Parent Doc:** [LITERATURE_REVIEW_LLM_GROUNDING.md](../../LITERATURE_REVIEW_LLM_GROUNDING.md)

---

## 1. What Quantization Is
* **Quantization** reduces the numerical precision of a model's weights (e.g., from 16-bit floating point `FP16` down to 4-bit integers `INT4`).
* **Why we need it:** An 8B parameter model in `FP16` takes **~16 GB VRAM** (too big for team laptops and tight on 12 GB servers). At 4-bit, it shrinks to **~5.2 GB**.

---

## 2. Key Quantization Formats in Our Stack
1. **GGUF `Q4_K_M` (Ollama / `llama.cpp` — Dev Laptops & Pilot):**
   * Uses **mixed-precision "K-quants"** (~4.89 bits per weight on average).
   * Keeps critical attention and down-projection tensors at 5–6 bits while compressing less sensitive layers to 4 bits.
   * Retains **~92–95%** of native `FP16` capability at half the memory.
2. **AWQ (Activation-aware Weight Quantization — Lin et al., MLSys 2024, vLLM Server):**
   * Protects the top **~1% most salient weights** (identified by activation magnitudes) before 4-bit rounding.
   * Optimized for high-throughput GPU serving kernels (e.g., Marlin in vLLM).
3. **KV-Cache Quantization (`OLLAMA_KV_CACHE_TYPE=q8_0`) + Flash Attention:**
   * Compresses the attention context cache from 16-bit to 8-bit, cutting context VRAM usage in **half** for `num_ctx = 4096–8192`.

---

## 3. The "Reasoning Cliff" in Financial Math
* **Key Research Finding:** Broad factual knowledge (e.g., MMLU) only drops **1–3%** under 4-bit quantization. However, **multi-step arithmetic and reasoning** suffer steeper drops because tiny rounding errors compound across Chain-of-Thought steps.
* **Mitigation in Our Project:**
  * Require explicit step-by-step arithmetic with cited inputs so errors are transparent.
  * Keep `Q4_K_M` as the baseline, with `Q5_K_M` / `Q6_K` (or `AWQ`/`FP8` on server) if arithmetic drift is observed during M4 evaluation.
  * Turn **off** Qwen3's verbose "thinking" mode in live QA to avoid high latency on local hardware.

---

## 4. Defense Q&A Cheat Sheet
> **Examiner:** *"Doesn't 4-bit quantization hurt financial accuracy?"*  
> **Answer:** *"Uniform 4-bit quantization can hurt multi-step math, which is why we use mixed-precision `Q4_K_M` (~4.89 BPW) in Ollama and `AWQ` in vLLM—both protect salient attention weights. We also enable `q8_0` KV-cache quantization to fit 4k–8k context windows cleanly on 4–12 GB VRAM."*
