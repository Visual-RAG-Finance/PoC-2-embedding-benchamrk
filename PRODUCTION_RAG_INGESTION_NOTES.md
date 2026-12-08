# Production-Grade Data Ingestion Pipeline for RAG — Reference Notes & Mapping to Group 24

**Source Article:** *Building a Production-Grade Data Ingestion Pipeline for RAG Systems (Production RAG Series — Part 1)* by Diwakar Kumar (Jul 27, 2026)  
**Purpose:** Structured Markdown study & backend design reference for Group 24's Finance Visual Document RAG Assistant.

---

## 1. Core Definition & Pipeline Boundary

> **"The ingestion pipeline is the freshness, consistency, and traceability layer of a production RAG system."**

If ingestion fails silently, the vector database keeps answering queries using **outdated, incomplete, or unauthorized** documents.

### Clean Boundary: Ingestion vs. Parsing

| Stage | Responsibilities | Why Separate Them? |
| :--- | :--- | :--- |
| **1. Data Ingestion** | Connect to sources, discover objects, download/save raw files, capture source & security metadata, detect create/update/delete, assign stable IDs, record checkpoints, emit queue events | Preserves raw files as a replayable source of truth; isolates acquisition failures from parsing failures |
| **2. Document Parsing & Cleaning** | Extract text, read layout, strip headers/footers, run OCR, extract tables, normalize content | Allows re-running an improved PDF parser (e.g., upgrading Docling/OCR) without re-downloading from source systems |

---

## 2. Reference Architecture

```mermaid
flowchart TD
    S[Sources: PDFs / APIs / DBs / SharePoint / Confluence / Tickets] --> C[Source-Specific Connectors]
    C --> D[Discovery & Change Detection]
    D --> R[(Raw Immutable Storage)]
    D --> M[(Document Registry & Metadata Store)]
    M --> Q[Event Queue / Job Queue]
    Q --> P[Parsing, Cleaning, Chunking & Embedding Pipeline]
```

### Key Building Blocks
- **Source Connectors:** Handle per-source auth, rate limits, pagination, and change tokens. Translate source output into a **Canonical Document Envelope** (`document_id`, `source`, `content.raw_uri` + `hash`, `security`, `timestamps`, `operation`).
- **Raw Immutable Storage:** Stores exact original bytes (PDF, HTML, JSON) so downstream parsing/embedding can always be replayed.
- **Document Registry:** Explicit operational state per document (`document_id`, `source_version`, `content_hash`, `status`, `permissions`, `raw_storage_uri`, `pipeline_version`).
- **Event Queue:** Decouples fast ingestion from slow OCR/VLM/embedding workers (`DOCUMENT_INGESTED`, `DOCUMENT_UPDATED`, `DOCUMENT_PERMISSIONS_UPDATED`, `DOCUMENT_DELETED`).

---

## 3. Four Ingestion Patterns

| Pattern | How It Works | Best Used For | Trade-Off / Caveat |
| :--- | :--- | :--- | :--- |
| **Full Snapshot** | Reads every item from the source | Initial load, disaster recovery, pipeline migration | Too expensive to run frequently; treat as controlled backfill |
| **Scheduled Incremental** | Polls `updated_at > last_watermark` or change tokens | Slowly changing sources with reliable timestamps/cursors | Save checkpoint **only after** batch succeeds |
| **Event-Driven** | Webhooks, object-created notifications, push events | Low-latency freshness without constant polling | Events can be duplicated or missed — pair with periodic reconciliation |
| **Change Data Capture (CDC)** | Reads database transaction logs (e.g., Debezium) | Frequently changing structured DB records (catalogs, tickets) | Captures inserts/updates/deletes without `updated_at`; rows still need document formatting |

---

## 4. Eight Production Reliability Pillars

1. **Stable Identity ≠ Content**
   - Keep a permanent `document_id` (e.g., UUID or `source:object_id`) that stays constant across edits, while `version` and `content_hash` change.
   - Never use **filename** (can rename or collide) or **content hash** (changes on every edit) as the sole document ID.
2. **Idempotency (Assume At-Least-Once Delivery)**
   - Retries and replayed events will happen; **duplicate delivery is possible, duplicate state must not be**.
   - Use idempotency keys (`document_id + source_version` or `document_id + content_hash`) and deterministic chunk/index upsert IDs (`document_id:version_id:chunk_id`).
3. **Change Detection & Dual Hashing**
   - Prefer source version/ETag → fallback to `SHA-256` content hashing.
   - Maintain both a **raw binary hash** (controls raw storage) and a **normalized text hash** (avoids re-embedding when only PDF metadata changed).
4. **Versioning & Atomic Activation**
   - Never overwrite active chunks in place. Follow an explicit state machine:
     ```text
     INGESTED ──▶ PARSED ──▶ CHUNKED ──▶ EMBEDDED ──▶ INDEXED ──▶ ACTIVE
     ```
   - Keep the previous version serving queries until the new version reaches `ACTIVE`.
5. **Deletion Handling & Tombstones**
   - Treat deletion as an explicit lifecycle event (`DOCUMENT_DELETED`), not silence.
   - Disable document, remove/deactivate chunks & embeddings, invalidate caches, and keep a **tombstone/audit record** rather than erasing operational history.
6. **Retry Classification & Dead-Letter Queues (DLQ)**
   - **Retryable** (429 rate limits, 5xx, timeouts): exponential backoff with jitter (`1s → 2s → 4s → 8s → 16s`).
   - **Non-retryable** (bad credentials, corrupted file, unsupported MIME, oversize): fail fast → send to **DLQ** with `failure_stage`, `error_type`, `attempt_count`, and `correlation_id` for alerting and replay.
7. **Independent Permission Tracking**
   - Capture `allowed_users`, `allowed_groups`, `classification`, and `tenant` at ingestion time.
   - Track `content_hash` and `permissions_hash` **separately**: when only permissions change, update retrieval filters & invalidate caches **immediately without re-embedding**.
8. **Backpressure & Priority Queues (Real-Time vs. Backfill)**
   - Enforce concurrency limits, batch caps, and separate queues so historical backfills never block urgent real-time updates:
     - Priority 10: Real-time updates, permission changes, deletions
     - Priority 2: Historical backfills (built into a versioned index, validated, then switched via blue-green cutover)

---

## 5. Observability, Lineage, SLOs & Testing

### Four Metric Categories
- **Freshness:** Sync lag, oldest unprocessed event, docs exceeding SLA.
- **Throughput:** Docs discovered/min, docs ingested/min, bytes ingested, backfill rate.
- **Reliability:** Success rate, retry count, DLQ size, checkpoint advancement *(monitor progress, not just process uptime!)*.
- **Data Quality:** Missing IDs/permissions, 0-byte files, unsupported MIME types, and the **Unexplained Document Gap**:
  $$\text{Source Objects Discovered} - \text{Active Documents Registered} = \text{Unexplained Gap}$$

### Testing Checklist Before Launch
- **Representative corpus:** New, updated, deleted, renamed, duplicate, large, 0-byte, unsupported, same-filename, and restricted-permission files.
- **5 test types:** Connector contract tests, idempotency (duplicate delivery) tests, mid-batch checkpoint recovery tests, failure-injection tests, and end-to-end retrieval validation (confirming a doc becomes searchable, obeys RBAC, and vanishes upon deletion).

---

## 6. Simplified Control Flow (Pseudocode Summary)

```python
new_hash = sha256(document.content)
current = registry.get_active_document(document_id)

if current and current.content_hash == new_hash:
    if current.permissions != document.permissions:
        registry.update_permissions(document_id, document.permissions)
        event_bus.publish("DOCUMENT_PERMISSIONS_UPDATED", document_id)
    return  # Safe no-op: content unchanged, no re-embedding needed

version_id = registry.create_pending_version(document_id, new_hash, document.permissions)
try:
    raw_uri = raw_store.write(f"{document_id}/{version_id}", document.content)
    registry.mark_ingested(document_id, version_id, raw_uri)
    event_bus.publish("DOCUMENT_INGESTED", document_id, version_id, raw_uri, new_hash)
except Exception as err:
    registry.mark_failed(document_id, version_id, str(err))
    raise
```

---

## 7. Quick Capstone Q&A Cheat Sheet (From the 10 Production Q&As)

| Question | Crisp Defense Answer |
| :--- | :--- |
| **Batch vs. Event vs. CDC?** | Batch for slow sources with timestamps; Events for low-latency pushes; CDC for DB tables. Production combines events/CDC + periodic reconciliation to catch missed events. |
| **How to prevent duplicates?** | Stable `document_id` (not filename) + idempotency key (`document_id + content_hash`) + deterministic chunk upserts (`doc_id:ver:chunk_id`). |
| **How to detect changes without reliable timestamps?** | Compare cheap metadata first (size/ETag), then `SHA-256` content hash; reprocess only if hash changed. |
| **Permissions changed, content unchanged?** | Track `permissions_hash` separately; update SQL access tables/filters immediately **without re-embedding**. |
| **Guarantee exactly-once?** | No—assume **at-least-once delivery** and make every stage **idempotent** so repeated delivery yields one correct final state. |
| **How to detect a silently unhealthy pipeline?** | Monitor **checkpoint advancement**, queue depth, DLQ spikes, and the source-vs-registry document gap—not just whether the worker process is alive. |

---

## 8. How This Maps to Group 24's Finance Visual Document RAG Assistant

| Principle in Article | Group 24 Implementation ([TECH_STACK.md](../docs/TECH_STACK.md) & [DATABASE.md](../docs/diagrams/DATABASE.md)) |
| :--- | :--- |
| **Clean Ingestion vs. Parsing Boundary** | FastAPI `POST /documents` saves the raw PDF to `storage/` and writes `documents.status = 'uploaded'`, then enqueues `ingest(document_id)` to **Redis + RQ**. The **worker** separately runs PyMuPDF, Docling, Tesseract OCR, VLM descriptions, and `BGE-M3` embeddings. |
| **Raw Immutable Storage** | Original uploaded PDFs live on server disk (`storage/`) behind a storage interface—allowing full re-parsing/re-embedding if Docling or `BGE-M3` settings change later. |
| **Explicit State Machine** | `documents.status` (`uploaded` → `processing` → `ready` / `failed`) + `stage` + `progress` + `error`. Retrieval SQL strictly filters `status = 'ready'`, preventing half-indexed chunks from ever being searched. |
| **Independent Permission Updates** | Audience rules live in `document_access`, `document_user_grants`, and `document_group_grants`—**completely decoupled from `chunks`**. Changing a document's audience takes effect immediately in SQL **with zero re-embedding**! |
| **Safe Deletion & Audit Preservation** | Deleting a document cascades to `pages`/`chunks`, removes files from `storage/`, sets `citations.chunk_id = NULL`, and keeps `document_access` / `message_sources` intact so revoked users' saved answers are hidden properly. |
| **High-Value Additions for Backend Build** | 1. Store `content_hash` (SHA-256) on `documents` to detect duplicate uploads.<br>2. Make RQ `ingest(document_id)` **idempotent** (clean partial rows before retry) and add cancellation checks if deleted mid-processing.<br>3. Classify retryable errors (Ollama timeout) vs. non-retryable errors (corrupted PDF → `status = 'failed'`).<br>4. Record `embedding_model` & `chunker_version` metadata for traceability when upgrading to Phase 2 (Khmer). |
