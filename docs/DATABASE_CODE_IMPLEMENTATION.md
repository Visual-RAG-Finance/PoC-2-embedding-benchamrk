# Group 24 — Database Code Implementation Guide: PostgreSQL 17 + pgvector

**Project:** Finance Visual Document RAG Assistant  
**Document Purpose:** Complete, step-by-step coding reference for implementing the database layer. This document contains the exact code files, directory structures, and terminal commands needed to build and run the database and vector search pipeline.  
**Constraint:** 100% on-premise, local Docker execution, zero cloud dependency.

---

## Directory Structure Overview

All database-related code lives within the `backend/` directory:

```text
backend/
├── alembic.ini                              # Alembic migration configuration
├── alembic/
│   ├── env.py                               # Alembic environment runner
│   └── versions/
│       └── 0001_init_schema.py              # Initial migration (extension + tables + indexes)
└── app/
    ├── config.py                            # Settings (DATABASE_URL)
    ├── database/
    │   ├── __init__.py                      # Package exports
    │   ├── session.py                       # SQLAlchemy engine & session factory
    │   └── models.py                        # Declarative models & HNSW index definition
    └── retrieval/
        └── search.py                        # Vector + keyword hybrid search service
```

---

## Step 1: Dependencies & Configuration

### 1.1 Dependencies (`backend/pyproject.toml`)
Ensure these packages are included under `[project.dependencies]`:

```toml
dependencies = [
    "fastapi",
    "uvicorn[standard]",
    "pydantic-settings",
    "sqlalchemy",
    "alembic",
    "psycopg[binary]",
    "pgvector",
]
```

Install packages via `uv`:
```bash
cd backend
uv sync
```

### 1.2 Application Settings (`backend/app/config.py`)
Ensure your settings expose the database connection URL:

```python
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file="../.env", extra="ignore")

    database_url: str = "postgresql+psycopg://rag:rag@localhost:5432/rag"
    chunk_tokens: int = 500
    top_k_retrieve: int = 20
    top_k_final: int = 5
    min_relevance_score: float = 0.3


settings = Settings()
```

---

## Step 2: Session & Engine Setup (`backend/app/database/session.py`)

Create the SQLAlchemy connection engine and the FastAPI session dependency:

```python
"""Database engine and session management."""

from collections.abc import Generator
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import settings

# Uses psycopg v3 driver: postgresql+psycopg://rag:rag@localhost:5432/rag
engine = create_engine(
    settings.database_url,
    pool_pre_ping=True,  # Automatically tests connection health before checkout
    echo=False,          # Set to True to debug generated SQL queries
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a database session per HTTP request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
```

---

## Step 3: Declarative Models & HNSW Index (`backend/app/database/models.py`)

Define the 8 core tables with cascading deletes, full-text search (`TSVECTOR`), and pgvector (`Vector(1024)`):

```python
"""SQLAlchemy models for users, documents, chunks, vectors, and chat history."""

import uuid
from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Table,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy declarative models."""

    pass


# Many-to-Many association table: Collections <-> Documents
collection_documents = Table(
    "collection_documents",
    Base.metadata,
    Column(
        "collection_id",
        UUID(as_uuid=True),
        ForeignKey("collections.id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column(
        "document_id",
        UUID(as_uuid=True),
        ForeignKey("documents.id", ondelete="CASCADE"),
        primary_key=True,
    ),
)


class User(Base):
    """Synchronized Keycloak user record."""

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    idp_subject: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    email: Mapped[str] = mapped_column(String(255), nullable=False)
    display_name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    role: Mapped[str] = mapped_column(String(50), nullable=False, default="employee")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    last_login_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False
    )


class Collection(Base):
    """User-defined document collections to scope retrieval queries."""

    __tablename__ = "collections"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    owner_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False
    )

    documents = relationship(
        "Document", secondary=collection_documents, back_populates="collections"
    )


class Document(Base):
    """Uploaded PDF document metadata and processing status."""

    __tablename__ = "documents"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    owner_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    visibility: Mapped[str] = mapped_column(
        String(20), nullable=False, default="private"
    )  # 'shared' or 'private'
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    storage_path: Mapped[str] = mapped_column(String(512), nullable=False)
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="uploaded"
    )  # 'uploaded', 'processing', 'ready', 'failed'
    stage: Mapped[str | None] = mapped_column(String(50), nullable=True)
    progress: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    pages = relationship("Page", back_populates="document", cascade="all, delete-orphan")
    chunks = relationship("Chunk", back_populates="document", cascade="all, delete-orphan")
    collections = relationship(
        "Collection", secondary=collection_documents, back_populates="documents"
    )


class Page(Base):
    """Metadata and rendered preview image for an individual PDF page."""

    __tablename__ = "pages"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    is_scanned: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    image_path: Mapped[str] = mapped_column(String(512), nullable=False)
    ocr_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)

    document = relationship("Document", back_populates="pages")


class Chunk(Base):
    """Granular extracted chunk (text, table, figure) with dense vector embeddings."""

    __tablename__ = "chunks"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    bbox: Mapped[dict[str, Any] | list[Any] | None] = mapped_column(JSONB, nullable=True)
    kind: Mapped[str] = mapped_column(
        String(20), nullable=False, default="text"
    )  # 'text', 'table', 'figure'
    content: Mapped[str] = mapped_column(Text, nullable=False)
    image_path: Mapped[str | None] = mapped_column(String(512), nullable=True)

    # 1. Full-Text Search keyword tokens
    tsv: Mapped[Any | None] = mapped_column(TSVECTOR, nullable=True)

    # 2. pgvector Dense Vector (1024 dimensions from BGE-M3)
    embedding = mapped_column(Vector(1024), nullable=False)

    document = relationship("Document", back_populates="chunks")

    __table_args__ = (
        # HNSW Index for sub-millisecond Cosine Distance search (<=>)
        Index(
            "idx_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        # GIN Index for fast Full-Text keyword matching
        Index("idx_chunks_tsv_gin", "tsv", postgresql_using="gin"),
        Index("idx_chunks_document_id", "document_id"),
    )


class Conversation(Base):
    """Chat thread scoped to an employee and an optional collection."""

    __tablename__ = "conversations"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    collection_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("collections.id", ondelete="SET NULL"), nullable=True
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False, default="New Conversation")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    messages = relationship("Message", back_populates="conversation", cascade="all, delete-orphan")


class Message(Base):
    """Individual question or grounded response in a conversation."""

    __tablename__ = "messages"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[str] = mapped_column(String(20), nullable=False)  # 'user' or 'assistant'
    content: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_status: Mapped[str | None] = mapped_column(
        String(20), nullable=True
    )  # 'grounded' or 'not_covered'
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    citations = relationship("Citation", back_populates="message", cascade="all, delete-orphan")
    conversation = relationship("Conversation", back_populates="messages")


class Citation(Base):
    """Verified metadata link between an assistant response and a document chunk."""

    __tablename__ = "citations"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    message_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("messages.id", ondelete="CASCADE"), nullable=False
    )
    chunk_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("chunks.id", ondelete="SET NULL"), nullable=True
    )
    document_name: Mapped[str] = mapped_column(String(255), nullable=False)
    page_number: Mapped[int] = mapped_column(Integer, nullable=False)
    bbox: Mapped[dict[str, Any] | list[Any] | None] = mapped_column(JSONB, nullable=True)

    message = relationship("Message", back_populates="citations")
```

---

## Step 4: Module Exports (`backend/app/database/__init__.py`)

Provide clean package exports for the rest of the application:

```python
"""Database module exporting models and session utilities."""

from app.database.models import (
    Base,
    Chunk,
    Citation,
    Collection,
    Conversation,
    Document,
    Message,
    Page,
    User,
    collection_documents,
)
from app.database.session import SessionLocal, engine, get_db

__all__ = [
    "Base",
    "Chunk",
    "Citation",
    "Collection",
    "Conversation",
    "Document",
    "Message",
    "Page",
    "User",
    "collection_documents",
    "SessionLocal",
    "engine",
    "get_db",
]
```

---

## Step 5: Alembic Migration Engine Setup

### 5.1 `backend/alembic.ini`
```ini
[alembic]
script_location = alembic
prepend_sys_path = .
version_path_separator = os
sqlalchemy.url =

[loggers]
keys = root,sqlalchemy,alembic

[handlers]
keys = console

[formatters]
keys = generic

[logger_root]
level = WARN
handlers = console
qualname =

[logger_sqlalchemy]
level = WARN
handlers =
qualname = sqlalchemy.engine

[logger_alembic]
level = INFO
handlers =
qualname = alembic

[handler_console]
class = StreamHandler
args = (sys.stderr,)
level = NOTSET
formatter = generic

[formatter_generic]
format = %(levelname)-5.5s [%(name)s] %(message)s
datefmt = %H:%M:%S
```

### 5.2 `backend/alembic/env.py`
```python
"""Alembic environment configuration linking settings and models."""

from logging.config import fileConfig
from alembic import context
from sqlalchemy import engine_from_config, pool

from app.config import settings
from app.database.models import Base

config = context.config

# Inject database URL from app settings
config.set_main_option("sqlalchemy.url", settings.database_url)

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def run_migrations_offline() -> None:
    url = config.get_main_option("sqlalchemy.url")
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )

    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
```

---

## Step 6: Initial Migration Script (`backend/alembic/versions/0001_init_schema.py`)

This script creates the `vector` extension, all 8 tables, foreign keys, and indexes:

```python
"""Initial schema: pgvector extension, all tables, HNSW index, and GIN index.

Revision ID: 0001
Revises:
Create Date: 2026-11-11
"""

from typing import Sequence, Union
import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Enable the pgvector extension (REQUIRED FIRST)
    op.execute("CREATE EXTENSION IF NOT EXISTS vector;")

    # 2. users table
    op.create_table(
        "users",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("idp_subject", sa.String(255), nullable=False, unique=True),
        sa.Column("email", sa.String(255), nullable=False),
        sa.Column("display_name", sa.String(255), nullable=True),
        sa.Column("role", sa.String(50), nullable=False, server_default="employee"),
        sa.Column("created_at", sa.DateTime, nullable=False, server_default=sa.func.now()),
        sa.Column("last_login_at", sa.DateTime, nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_users_idp_subject", "users", ["idp_subject"], unique=True)

    # 3. collections table
    op.create_table(
        "collections",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("owner_id", sa.String(255), nullable=False),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("created_at", sa.DateTime, nullable=False, server_default=sa.func.now()),
        sa.Column("updated_at", sa.DateTime, nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_collections_owner_id", "collections", ["owner_id"])

    # 4. documents table
    op.create_table(
        "documents",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("owner_id", sa.String(255), nullable=False),
        sa.Column("visibility", sa.String(20), nullable=False, server_default="private"),
        sa.Column("filename", sa.String(255), nullable=False),
        sa.Column("storage_path", sa.String(512), nullable=False),
        sa.Column("page_count", sa.Integer, nullable=False, server_default="0"),
        sa.Column("summary", sa.Text, nullable=True),
        sa.Column("status", sa.String(20), nullable=False, server_default="uploaded"),
        sa.Column("stage", sa.String(50), nullable=True),
        sa.Column("progress", sa.Integer, nullable=False, server_default="0"),
        sa.Column("error", sa.Text, nullable=True),
        sa.Column("created_at", sa.DateTime, nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_documents_owner_id", "documents", ["owner_id"])

    # 5. collection_documents (Many-to-Many join table)
    op.create_table(
        "collection_documents",
        sa.Column(
            "collection_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("collections.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column(
            "document_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            primary_key=True,
        ),
    )

    # 6. pages table
    op.create_table(
        "pages",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "document_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("page_number", sa.Integer, nullable=False),
        sa.Column("is_scanned", sa.Boolean, nullable=False, server_default="false"),
        sa.Column("image_path", sa.String(512), nullable=False),
        sa.Column("ocr_confidence", sa.Float, nullable=True),
    )

    # 7. chunks table (text + tsvector + vector(1024))
    op.create_table(
        "chunks",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "document_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("documents.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("page_number", sa.Integer, nullable=False),
        sa.Column("bbox", postgresql.JSONB, nullable=True),
        sa.Column("kind", sa.String(20), nullable=False, server_default="text"),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("image_path", sa.String(512), nullable=True),
        sa.Column("tsv", postgresql.TSVECTOR, nullable=True),
        sa.Column("embedding", sa.Text, nullable=False),
    )

    # Convert embedding column to vector(1024)
    op.execute("ALTER TABLE chunks ALTER COLUMN embedding TYPE vector(1024) USING NULL;")

    # HNSW index for sub-millisecond cosine similarity search
    op.execute("""
        CREATE INDEX idx_chunks_embedding_hnsw
        ON chunks
        USING hnsw (embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 64);
    """)

    # GIN index for fast keyword full-text search
    op.execute("""
        CREATE INDEX idx_chunks_tsv_gin
        ON chunks
        USING gin (tsv);
    """)

    op.create_index("ix_chunks_document_id", "chunks", ["document_id"])

    # 8. conversations table
    op.create_table(
        "conversations",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("user_id", sa.String(255), nullable=False),
        sa.Column(
            "collection_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("collections.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("title", sa.String(255), nullable=False, server_default="New Conversation"),
        sa.Column("created_at", sa.DateTime, nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_conversations_user_id", "conversations", ["user_id"])

    # 9. messages table
    op.create_table(
        "messages",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "conversation_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("conversations.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("evidence_status", sa.String(20), nullable=True),
        sa.Column("created_at", sa.DateTime, nullable=False, server_default=sa.func.now()),
    )

    # 10. citations table
    op.create_table(
        "citations",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "message_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("messages.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "chunk_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("chunks.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("document_name", sa.String(255), nullable=False),
        sa.Column("page_number", sa.Integer, nullable=False),
        sa.Column("bbox", postgresql.JSONB, nullable=True),
    )


def downgrade() -> None:
    op.drop_table("citations")
    op.drop_table("messages")
    op.drop_table("conversations")
    op.execute("DROP INDEX IF EXISTS idx_chunks_embedding_hnsw;")
    op.execute("DROP INDEX IF EXISTS idx_chunks_tsv_gin;")
    op.drop_table("chunks")
    op.drop_table("pages")
    op.drop_table("collection_documents")
    op.drop_table("documents")
    op.drop_table("collections")
    op.drop_table("users")
    op.execute("DROP EXTENSION IF EXISTS vector;")
```

---

## Step 7: Retrieval Service Code (`backend/app/retrieval/search.py`)

Here is the Python implementation that queries `pgvector` with strict SQL access filtering:

```python
"""Hybrid search service enforcing access rules and pgvector cosine distance."""

from typing import Any
from uuid import UUID
from sqlalchemy.orm import Session
from sqlalchemy import text


def search_chunks_hybrid(
    db: Session,
    query_vector: list[float],
    query_text: str,
    current_user_id: str,
    collection_id: UUID | None = None,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """
    Executes hybrid retrieval:
      1. Dense vector similarity search via pgvector (HNSW)
      2. Full-Text keyword search via PostgreSQL FTS (GIN)
      3. Strict access isolation: status = 'ready' AND (shared OR owner_id)
      4. Merged with Reciprocal Rank Fusion (RRF)
    """
    sql = """
    WITH vector_hits AS (
        SELECT 
            c.id,
            c.document_id,
            c.page_number,
            c.bbox,
            c.kind,
            c.content,
            c.image_path,
            d.filename AS document_name,
            1 - (c.embedding <=> :query_vector::vector) AS score,
            ROW_NUMBER() OVER (ORDER BY c.embedding <=> :query_vector::vector) AS rank
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        LEFT JOIN collection_documents cd ON cd.document_id = d.id
        WHERE d.status = 'ready'
          AND (d.visibility = 'shared' OR d.owner_id = :user_id)
          AND (:collection_id IS NULL OR cd.collection_id = :collection_id)
        LIMIT :limit
    ),
    keyword_hits AS (
        SELECT 
            c.id,
            c.document_id,
            c.page_number,
            c.bbox,
            c.kind,
            c.content,
            c.image_path,
            d.filename AS document_name,
            ts_rank_cd(c.tsv, plainto_tsquery('english', :query_text)) AS score,
            ROW_NUMBER() OVER (ORDER BY ts_rank_cd(c.tsv, plainto_tsquery('english', :query_text)) DESC) AS rank
        FROM chunks c
        JOIN documents d ON c.document_id = d.id
        LEFT JOIN collection_documents cd ON cd.document_id = d.id
        WHERE d.status = 'ready'
          AND (d.visibility = 'shared' OR d.owner_id = :user_id)
          AND (:collection_id IS NULL OR cd.collection_id = :collection_id)
          AND c.tsv @@ plainto_tsquery('english', :query_text)
        LIMIT :limit
    )
    SELECT 
        COALESCE(v.id, k.id) AS chunk_id,
        COALESCE(v.document_id, k.document_id) AS document_id,
        COALESCE(v.page_number, k.page_number) AS page_number,
        COALESCE(v.bbox, k.bbox) AS bbox,
        COALESCE(v.kind, k.kind) AS kind,
        COALESCE(v.content, k.content) AS content,
        COALESCE(v.image_path, k.image_path) AS image_path,
        COALESCE(v.document_name, k.document_name) AS document_name,
        -- Reciprocal Rank Fusion (RRF) formula: 1 / (60 + rank)
        COALESCE(1.0 / (60 + v.rank), 0.0) + COALESCE(1.0 / (60 + k.rank), 0.0) AS rrf_score
    FROM vector_hits v
    FULL OUTER JOIN keyword_hits k ON v.id = k.id
    ORDER BY rrf_score DESC
    LIMIT :limit;
    """

    params = {
        "query_vector": str(query_vector),
        "query_text": query_text,
        "user_id": current_user_id,
        "collection_id": str(collection_id) if collection_id else None,
        "limit": limit,
    }

    results = db.execute(text(sql), params).fetchall()
    return [dict(row._mapping) for row in results]
```

---

## Step 8: Terminal Commands to Run Everything

To build the database and apply the schema on any team machine:

```bash
# 1. Start the PostgreSQL 17 + pgvector container
docker compose up -d postgres

# 2. Enter the backend directory
cd backend

# 3. Synchronize Python packages
uv sync

# 4. Apply the Alembic migration to create all tables and indexes
uv run alembic upgrade head

# 5. Sanity check: confirm the vector extension is working
uv run python -c "from app.database.session import SessionLocal; from sqlalchemy import text; db = SessionLocal(); print('Extension version:', db.execute(text(\"SELECT extversion FROM pg_extension WHERE extname = 'vector';\")).fetchone()); db.close()"
```
