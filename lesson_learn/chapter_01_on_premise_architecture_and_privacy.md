# Chapter 1 — On-Premise Architecture, Privacy & Why No LangChain

## 1. The Core Constraint: Nothing Leaves the Company Network
Financial reports, internal statements, and employee questions are confidential. That single business requirement shaped every technical decision in our stack ([TECH_STACK.md](../TECH_STACK.md), [LOCAL_RAG_ARCHITECTURE.md](../LOCAL_RAG_ARCHITECTURE.md)):

- **No cloud AI APIs** (no OpenAI, Claude, Gemini API, or hosted LangSmith tracing) at runtime.
- **No cloud auth** (no Clerk/Auth0/Firebase Auth): we use self-hosted **Keycloak (OIDC)** inside the company network, storing **zero passwords** in our own PostgreSQL database.
- **One installation per company:** Packaged with Docker Compose on the company's own Linux GPU server (with Caddy for internal HTTPS).

## 2. Model Serving: Ollama Now, vLLM Later (Same Code)
- **Lesson:** Never hardcode model endpoints or vendor SDKs.
- Both **Ollama** (great for dev laptops and small demos) and **vLLM** (high-throughput continuous batching for larger companies) expose an **OpenAI-compatible `/v1` API**.
- By reading `LLM_BASE_URL`, `LLM_MODEL`, and `VLM_MODEL` from `.env`, we can scale from a laptop to a multi-user company GPU server with **zero code changes**.

## 3. Why We Built the RAG Pipeline Directly (No LangChain / LlamaIndex)
Early on, it was tempting to use LangChain. Analyzing our actual pipeline taught us an important engineering lesson:
- The hardest parts of a **real** financial RAG system—**SQL RBAC pre-filtering**, **page + bounding-box citation provenance**, **selective VLM visual routing**, **strict buffered `NOT_COVERED` gating**, and **cascading deletes**—are *custom logic* that frameworks hide or fight against.
- Writing direct Python functions (`parse → chunk → embed → store → retrieve → rerank → vision → generate → validate`) keeps the core RAG to ~300–500 readable lines that every student on the team can debug and defend.

## 4. Key Takeaways to Remember
1. **Privacy is an architectural decision, not a feature you add later.**
2. **Keep model names, URLs, and devices in config (`.env`), never in code.**
3. **Avoid heavy abstractions when your core value is custom citations, security, and visual routing.**
