# Group 24 — Database Implementation Guide: PostgreSQL 17 + pgvector (HNSW)

**Project:** Finance Visual Document RAG Assistant  
**Document Purpose:** Complete technical implementation guide and architectural reference for setting up, configuring, and operating PostgreSQL 17 with the `pgvector` extension.  
**Deployment Model:** On-premise, 100% local inside the company network (no cloud dependencies).  

---

## 1. Architectural Overview: Why a Single Database?

In typical RAG prototypes, developers often split data across two engines: an SQL database for relational data and a separate specialized cloud vector database (e.g., Pinecone, Weaviate, Milvus).

For this project, we intentionally use **one single database engine: PostgreSQL 17 with the `pgvector` extension**.

```
React (Vite) ──REST/SSE──▶ FastAPI ──▶ PostgreSQL 17 + pgvector (Port 5432)
                                       ├── Users & Auth Mappings (Keycloak)
                                       ├── Documents & Page Metadata
                                       ├── Chunks & Text Content
                                       ├── Keyword Index (PostgreSQL FTS - GIN)
                                       ├── 1024-dim Vector Embeddings (BGE-M3)
                                       ├── Vector Graph Index (HNSW)
                                       ├── Conversations, Messages & Citations
                                       └── SQL Access Isolation (shared OR owner_id)
```

### Key Architectural Benefits:
1. **Deterministic Access Control in SQL (Non-Negotiable Rule):**  
   Security is enforced directly in SQL:
   ```sql
   WHERE (documents.visibility = 'shared' OR documents.owner_id = :current_user_id)
     AND documents.status = 'ready'
   ```
   External vector databases struggle with relational authorization. Storing vectors inside PostgreSQL guarantees that vector similarity calculations and user permission checks run atomically in the exact same query, eliminating data leaks.
2. **Atomic Cascade Deletions:**  
   When a document is deleted by an owner or admin, PostgreSQL's `ON DELETE CASCADE` instantly removes the document, pages, chunks, and vector embeddings in a single ACID transaction. No orphan vectors remain.
3. **Native Hybrid Search:**  
   Combines semantic similarity (`pgvector` dense search) and exact keyword matching (PostgreSQL Full-Text Search `tsvector`) in one engine.
4. **100% On-Premise Compliance:**  
   Proprietary corporate financial data never leaves the local machine or company server.

---

## 2. Relational Storage vs. pgvector Storage

`pgvector` is not a standalone server; it is an extension running inside PostgreSQL.

```sql
CREATE TABLE chunks (
    -- 1. Standard PostgreSQL Fields (Relational & Layout Metadata)
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID REFERENCES documents(id) ON DELETE CASCADE,
    page_number INTEGER NOT NULL,
    bbox JSONB,                          -- [x0, y0, x1, y1] coordinates on page
    kind VARCHAR(20) NOT NULL,           -- 'text', 'table', or 'figure'
    content TEXT NOT NULL,               -- Plain text extracted from PDF
    image_path VARCHAR(512),             -- Crop path for tables/figures

    -- 2. Standard PostgreSQL Keyword Search Column
    tsv TSVECTOR,                        -- GIN-indexed keyword tokens

    -- 3. pgvector Column (Dense Semantic Embedding)
    embedding VECTOR(1024) NOT NULL      -- 1024-dimensional float array from BGE-M3
);
```

| Component | What It Stores / Manages |
| :--- | :--- |
| **PostgreSQL (Standard)** | Users, document metadata, processing status, page numbers, bounding boxes, chat conversations, verified citations, and Full-Text Search tokens (`tsv`). |
| **pgvector (Extension)** | The 1,024-number mathematical fingerprint (`vector(1024)`), vector distance operators (`<=>`, `<#>`), and the HNSW graph index. |

---

## 3. Core Technical Concepts

### 3.1 `vector(1024)`
* A vector is an ordered array of 1,024 32-bit floating-point numbers produced by the **BGE-M3** model.
* Storage size: $1,024 \times 4\text{ bytes} = 4,096\text{ bytes} \approx 4\text{ KB}$ per chunk.
* 300,000 chunks (~1,000 financial documents) require only $\approx 1.2\text{ GB}$ of RAM/storage.

### 3.2 BGE-M3 (The Embedding Model)
* **Multi-Lingual:** Trained on 100+ languages including English and Khmer. Phase 1 uses English; Phase 2 introduces Khmer without needing to swap models or re-embed existing documents.
* **Large Context:** Supports up to 8,192 tokens (well above standard 512-token limits).
* Runs locally in the background worker via `sentence-transformers`.

### 3.3 Vector Math & Cosine Similarity
Vector comparison measures the angle $\theta$ between the user's question $\mathbf{q}$ and document chunk $\mathbf{d}$ in 1,024-dimensional space:

$$\text{Cosine Similarity}(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q} \cdot \mathbf{d}}{\|\mathbf{q}\| \|\mathbf{d}\|} = \cos(\theta)$$

* Angle $\theta \approx 0^\circ \implies \cos(0) = 1.0$ (Identical semantic meaning).
* Angle $\theta \approx 90^\circ \implies \cos(90) = 0.0$ (Unrelated concepts).
* `pgvector` Distance Operator (`<=>`): $\text{Cosine Distance} = 1 - \text{Cosine Similarity}$.
* *Optimization:* When embeddings are normalized ($\|\mathbf{u}\| = 1.0$) at ingest, inner product (`<#>`) yields identical ranking with faster CPU execution.

### 3.4 HNSW Index (Hierarchical Navigable Small World)
* Multi-layer graph algorithm for Approximate Nearest Neighbor (ANN) search.
* **Top layers:** Long-distance links across concept clusters (fast express transit).
* **Bottom layer (Layer 0):** Dense local neighborhood connections containing all chunks.
* Search complexity: $O(\log N)$ instead of brute-force $O(N)$, returning top matches in $< 5\text{ ms}$.
* Configuration parameters:
  * `m = 16`: Number of bidirectional connections per node.
  * `ef_construction = 64`: Evaluation depth during graph build.
  * `hnsw.ef_search = 40`: Traversal depth at query time.

---

## 4. Step-by-Step Implementation Guide

### Phase 1: Container Infrastructure (Docker)
In root `docker-compose.yml`:
```yaml
services:
  postgres:
    image: pgvector/pgvector:pg17
    environment:
      POSTGRES_USER: rag
      POSTGRES_PASSWORD: rag
      POSTGRES_DB: rag
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data
```
Run command:
```bash
docker compose up -d postgres
```

### Phase 2: Python Tooling & Drivers
In `backend/pyproject.toml`, the required dependencies are locked:
* `psycopg[binary]`
* `sqlalchemy`
* `pgvector`
* `alembic`

Run command:
```bash
cd backend
uv sync
```

### Phase 3: Connection & Session Factory
* `backend/app/config.py`: Holds `database_url = "postgresql+psycopg://rag:rag@localhost:5432/rag"`.
* `backend/app/database/session.py`: Instantiates `engine = create_engine(settings.database_url, pool_pre_ping=True)` and defines `get_db()` dependency.

### Phase 4: Schema Definition
In `backend/app/database/models.py`:
* Define all 8 models: `User`, `Collection`, `Document`, `Page`, `Chunk`, `Conversation`, `Message`, `Citation`.
* Define `Chunk.embedding = mapped_column(Vector(1024))`.
* Attach HNSW index and GIN index inside `__table_args__`.

### Phase 5: Alembic Migration Engine
* `backend/alembic.ini`: Specifies script location.
* `backend/alembic/env.py`: Connects dynamically to `settings.database_url` and loads `Base.metadata`.
* `backend/alembic/versions/0001_init_schema.py`:
  1. `op.execute("CREATE EXTENSION IF NOT EXISTS vector;")`
  2. Table creations in relational dependency order.
  3. Index creation for HNSW and GIN.

Run command:
```bash
cd backend
uv run alembic upgrade head
```

### Phase 6: Verification & Sanity Checks
Verify via terminal command:
```bash
uv run python -c "from app.database.session import SessionLocal; from sqlalchemy import text; db = SessionLocal(); print(db.execute(text(\"SELECT extversion FROM pg_extension WHERE extname = 'vector';\")).fetchone()); db.close()"
```

---

## 5. Ingestion Pipeline: How Vectors are Written

```
PDF File ──▶ Docling & PyMuPDF (Text, Tables, Crops)
                │
                ▼
             Chunker (~500 tokens, keeps page number & bbox)
                │
                ▼
             BGE-M3 (SentenceTransformers)
             Runs locally: text ──▶ 1024-dim normalized float array
                │
                ▼
             Atomic Bulk INSERT into chunks table:
             (document_id, page_number, bbox, kind, content, tsv, embedding)
                │
                ▼
             PostgreSQL automatically links vector into HNSW graph in memory
```

* Figures and tables are cropped as PNG images.
* A local VLM generates a 1–2 sentence description.
* The description is embedded with BGE-M3 and saved as a `kind='figure'` chunk, allowing text questions to find charts.

---

## 6. Retrieval Pipeline: How Vectors are Queried

When a user asks: *"What was our operating profit in FY2023?"*

```
Question ──▶ BGE-M3 ──▶ 1024-dim Query Vector
                           │
                           ▼
               PostgreSQL 17 (Hybrid Search)
               ├── Branch 1: pgvector HNSW Cosine Search (Top 20)
               └── Branch 2: PostgreSQL FTS Keyword Match (Top 20)
                           │
                           ▼
               Reciprocal Rank Fusion (RRF) Merge
                           │
                           ▼
               bge-reranker-v2-m3 (Top 20 ──▶ Top 5 Chunks)
                           │
                           ▼
               Pass to Qwen3 Answer LLM (Evidence Only)
```

### Retrieval SQL with Access Control:
```sql
SELECT 
    c.id,
    c.document_id,
    c.page_number,
    c.bbox,
    c.kind,
    c.content,
    1 - (c.embedding <=> :query_vector::vector) AS similarity_score
FROM chunks c
JOIN documents d ON c.document_id = d.id
LEFT JOIN collection_documents cd ON cd.document_id = d.id
WHERE d.status = 'ready'
  AND (d.visibility = 'shared' OR d.owner_id = :current_user_id)
  AND (:collection_id IS NULL OR cd.collection_id = :collection_id)
ORDER BY c.embedding <=> :query_vector::vector
LIMIT 20;
```

---

## 7. Automated Testing Strategy

Per project rules, every database and retrieval change must include automated tests in `backend/tests/`:

1. **Access Isolation Test (`test_access_control.py`):**
   * Prove that User A cannot retrieve User B's private documents via vector search.
2. **Citation Integrity Test (`test_citations.py`):**
   * Prove that citations to non-retrieved chunk IDs are dropped by the backend.
3. **Not-Covered Grounding Test (`test_relevance_threshold.py`):**
   * Prove that when max similarity score is below `MIN_RELEVANCE_SCORE` (0.3), the LLM is blocked and closest document summaries are returned.

---

## 8. Hardware & Performance Tuning

Configure PostgreSQL in `docker-compose.yml` for optimal memory utilization:

```yaml
postgres:
  image: pgvector/pgvector:pg17
  command: postgres -c shared_buffers=1GB -c maintenance_work_mem=512MB
```

* `shared_buffers = 1GB`: Ensures the HNSW graph stays cached in memory for sub-5ms responses.
* `maintenance_work_mem = 512MB`: Accelerates HNSW index builds during bulk ingestion.

---

## 9. Developer Cheat Sheet & Troubleshooting

| Problem | Cause | Solution |
| :--- | :--- | :--- |
| `Bind for 0.0.0.0:5432 failed` | Local PostgreSQL already running on Windows host | Stop local Windows service: `Stop-Service -Name postgresql*` |
| `type "vector" does not exist` | Migration missed `CREATE EXTENSION` | Ensure `CREATE EXTENSION IF NOT EXISTS vector;` runs first |
| Reset database completely | Corrupted or messy test data | Run `docker compose down -v` then `docker compose up -d postgres` and `uv run alembic upgrade head` |
| Inspect database with GUI | Need to see tables and vectors | Connect DBeaver or TablePlus to `localhost:5432` (db: `rag`, user: `rag`, pass: `rag`) |
