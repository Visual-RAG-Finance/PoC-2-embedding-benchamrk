# Chapter 7 — Database Design, SQL RBAC, Collections & Async Workers

## 1. Why One PostgreSQL 17 + `pgvector` Database Beats a Separate Vector DB
Using Chroma, Qdrant, or Milvus alongside PostgreSQL creates **dual-database sync bugs** (deleted documents lingering in the vector store, or permission updates falling out of sync).
Putting everything in **PostgreSQL 17 + `pgvector` + `GIN tsvector`** ([DATABASE.md](../diagrams/DATABASE.md)) gives us:
- **Atomic access control** inside one SQL query.
- **Transactional cascading deletes** (`documents` → `pages`, `chunks`, `collection_documents`).
- **One backup** (`pg_dump` + `storage/` folder) for company IT admins.

## 2. Access Control Lives in SQL — NEVER in the Prompt
Prompt-level security (*"Don't mention restricted documents"*) is easily bypassed. In our design:
- **Both** the `pgvector` branch and the PostgreSQL FTS branch apply the exact same SQL `WHERE` filter:
  - `documents.status = 'ready'`
  - User is `admin`, OR document is `shared` (company-wide), OR user is the `owner`, OR user has a row in `document_user_grants` / verified group in `document_group_grants`.
- **Personal Collections (`collections`):** A selected collection adds an extra `AND` filter to narrow context (e.g., *HR* vs. *Financials*). **A collection can never grant access to an unauthorized document.**
- **Revoked Access on Saved Answers:** `message_sources` tracks every document used to generate an answer. If a user later loses access to any source document, that saved answer is hidden and excluded from future conversation context.

## 3. Deleting Documents Without Breaking Chat History
- Deleting a document removes its PDF/PNG files from `storage/` and cascades `pages` and `chunks`, setting `citations.chunk_id = NULL` while keeping `document_name` and `page_number` so previously authorized chat history renders cleanly as *"source unavailable"*.

## 4. Why Heavy Ingestion Must Run in Async Background Workers (`RQ + Redis`)
Our CPU profiling proved that parsing and embedding a multi-hundred-page financial PDF takes **minutes** (18.6 min for 884 chunks on a CPU laptop).
- Running PDF parsing, OCR, VLM figure descriptions, or `BGE-M3` embedding inside a FastAPI request handler would **time out HTTP requests and freeze the API** for every other employee.
- **Solution:** FastAPI only saves the PDF, marks `status = 'uploaded'`, and pushes a job to **Redis**. A separate **RQ worker** process runs the heavy ingestion pipeline while the UI polls progress.

## 5. Key Takeaways to Remember
1. **Enforce RBAC in SQL `WHERE` clauses on every retrieval branch** and always write a negative test proving an unauthorized user gets `0` chunks.
2. **One database (`PostgreSQL + pgvector`) simplifies security, deletes, and on-premise backups.**
3. **Never run ML/PDF ingestion inside web API request handlers.**
