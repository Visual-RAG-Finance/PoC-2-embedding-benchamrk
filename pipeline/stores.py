"""
Stage 5: Swappable Vector & Keyword Stores

Competitors:
  - numpy    : Exact in-memory float32 cosine + Python Okapi BM25 (zero Docker)
  - sqlite   : Single-file SQLite + sqlite-vec (dense) + built-in FTS5 bm25() (zero Docker)
  - pgvector : PostgreSQL 17 + pgvector HNSW (vector_cosine_ops) + GIN tsvector ('english')
"""

import math
import os
import re
import sqlite3
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_DIR / "data" / "cache"
DEFAULT_PG_URL = os.environ.get("DATABASE_URL", "postgresql://rag:rag@localhost:5432/rag")


# ==========================================
# TOKENIZERS & PURE-PYTHON BM25
# ==========================================

def tokenize_standard(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def tokenize_financial(text: str) -> list[str]:
    """
    Refined financial tokenizer: preserves accounting negatives '(4,890)' -> 'neg_4890',
    comma-normalized numbers '4,200' -> '4200', and hyphenated codes '10-k' / 'non-gaap'.
    Intentionally avoids naive 'FY2024 -> fiscal' expansion that diluted BM25 scores on q06.
    """
    text_lower = text.lower()
    tokens: list[str] = []
    for m in re.finditer(r"\((\d{1,3}(?:,\d{3})+|\d+)\)", text_lower):
        tokens.append(f"neg_{m.group(1).replace(',', '')}")
    for m in re.finditer(r"\b\d{1,3}(?:,\d{3})+\b", text_lower):
        tokens.append(m.group(0).replace(",", ""))
    for m in re.finditer(r"\b[a-z0-9]+(?:-[a-z0-9]+)+\b", text_lower):
        tokens.append(m.group(0))
    tokens.extend(re.findall(r"[a-z0-9]+", text_lower))
    return tokens


class PythonBM25:
    def __init__(self, texts: list[str], tokenizer=tokenize_standard, k1: float = 1.5, b: float = 0.75):
        self.tokenizer = tokenizer
        self.k1 = k1
        self.b = b
        self.n_docs = len(texts)
        self.doc_lens: list[int] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        df: Counter = Counter()

        for doc_idx, text in enumerate(texts):
            counts = Counter(self.tokenizer(text))
            self.doc_lens.append(sum(counts.values()))
            for term, tf in counts.items():
                df[term] += 1
                self.postings[term].append((doc_idx, tf))

        self.avgdl = sum(self.doc_lens) / max(self.n_docs, 1)
        self.idf = {
            term: math.log((self.n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in self.tokenizer(query):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_idx, tf in self.postings[term]:
                dl = self.doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0) / denom)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]


# ==========================================
# BASE STORE INTERFACE
# ==========================================

class BaseStore:
    name: str

    def index(self, chunks: list[dict], embeddings: np.ndarray, key: str) -> dict:
        raise NotImplementedError

    def search_dense(self, query_vec: np.ndarray, top_k: int = 20) -> list[tuple[int, float]]:
        raise NotImplementedError

    def search_keyword(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        raise NotImplementedError


# ==========================================
# 1. NUMPY STORE (EXACT COSINE + PYTHON BM25)
# ==========================================

class NumpyStore(BaseStore):
    name = "numpy"

    def __init__(self, tokenizer_mode: str = "financial"):
        self.tokenizer_mode = tokenizer_mode
        self.embeddings: np.ndarray | None = None
        self.bm25_std: PythonBM25 | None = None
        self.bm25_fin: PythonBM25 | None = None

    def index(self, chunks: list[dict], embeddings: np.ndarray, key: str) -> dict:
        t0 = time.perf_counter()
        self.embeddings = embeddings.astype(np.float32)
        texts = [c["content"] for c in chunks]
        self.bm25_std = PythonBM25(texts, tokenizer=tokenize_standard)
        self.bm25_fin = PythonBM25(texts, tokenizer=tokenize_financial)
        return {
            "store": self.name,
            "index_time_s": round(time.perf_counter() - t0, 3),
            "vector_bytes_mb": round(self.embeddings.nbytes / (1024 ** 2), 2),
        }

    def search_dense(self, query_vec: np.ndarray, top_k: int = 20) -> list[tuple[int, float]]:
        scores = self.embeddings @ query_vec
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [(int(i), float(scores[i])) for i in top_idx]

    def search_keyword(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        idx = self.bm25_fin if self.tokenizer_mode == "financial" else self.bm25_std
        return idx.search(query, top_k=top_k)


# ==========================================
# 2. SQLITE STORE (SQLITE-VEC + NATIVE FTS5)
# ==========================================

def _serialize_f32(vec: np.ndarray) -> bytes:
    return struct.pack(f"{len(vec)}f", *vec.tolist())


class SQLiteStore(BaseStore):
    name = "sqlite"

    def __init__(self):
        self.conn: sqlite3.Connection | None = None
        self.db_path: Path | None = None

    def index(self, chunks: list[dict], embeddings: np.ndarray, key: str) -> dict:
        try:
            import sqlite_vec
        except ImportError as exc:
            raise ImportError(
                "SQLiteStore requires 'sqlite-vec'. Install with: pip install sqlite-vec"
            ) from exc

        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        safe_key = re.sub(r"[^a-zA-Z0-9_]", "_", key)
        self.db_path = CACHE_DIR / f"sqlite_{safe_key}.db"
        dim = int(embeddings.shape[1])

        t0 = time.perf_counter()
        if self.db_path.exists():
            self.db_path.unlink()

        self.conn = sqlite3.connect(str(self.db_path))
        self.conn.enable_load_extension(True)
        sqlite_vec.load(self.conn)
        self.conn.enable_load_extension(False)

        cur = self.conn.cursor()
        cur.execute(
            f"CREATE VIRTUAL TABLE vec_chunks USING vec0(embedding float[{dim}] distance_metric=cosine)"
        )
        cur.execute("CREATE VIRTUAL TABLE fts_chunks USING fts5(content)")

        for idx, (chunk, vec) in enumerate(zip(chunks, embeddings)):
            cur.execute("INSERT INTO vec_chunks(rowid, embedding) VALUES (?, ?)", (idx, _serialize_f32(vec)))
            cur.execute("INSERT INTO fts_chunks(rowid, content) VALUES (?, ?)", (idx, chunk["content"]))
        self.conn.commit()

        return {
            "store": self.name,
            "db_path": str(self.db_path),
            "index_time_s": round(time.perf_counter() - t0, 3),
            "disk_mb": round(self.db_path.stat().st_size / (1024 ** 2), 2),
        }

    def search_dense(self, query_vec: np.ndarray, top_k: int = 20) -> list[tuple[int, float]]:
        rows = self.conn.execute(
            "SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? ORDER BY distance LIMIT ?",
            (_serialize_f32(query_vec), top_k),
        ).fetchall()
        return [(int(rowid), float(1.0 - dist)) for rowid, dist in rows]

    def search_keyword(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        terms = re.findall(r"[a-zA-Z0-9]+", query)
        if not terms:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in terms)
        rows = self.conn.execute(
            "SELECT rowid, bm25(fts_chunks) AS score FROM fts_chunks "
            "WHERE fts_chunks MATCH ? ORDER BY score LIMIT ?",
            (fts_query, top_k),
        ).fetchall()
        # FTS5 bm25() returns negative scores (more negative = better)
        return [(int(rowid), float(-score)) for rowid, score in rows]


# ==========================================
# 3. PGVECTOR STORE (POSTGRESQL 17 HNSW + FTS)
# ==========================================

class PgVectorStore(BaseStore):
    name = "pgvector"

    def __init__(self, database_url: str = DEFAULT_PG_URL):
        self.database_url = database_url
        self.conn = None
        self.table_name = ""

    def index(self, chunks: list[dict], embeddings: np.ndarray, key: str) -> dict:
        try:
            import psycopg
            from pgvector.psycopg import register_vector
        except ImportError as exc:
            raise ImportError(
                'PgVectorStore requires psycopg and pgvector. Install with: pip install "psycopg[binary]" pgvector'
            ) from exc

        safe_key = re.sub(r"[^a-zA-Z0-9_]", "_", key.lower())[:48]
        self.table_name = f"poc_exp_{safe_key}"
        dim = int(embeddings.shape[1])

        t0 = time.perf_counter()
        self.conn = psycopg.connect(self.database_url, autocommit=True)
        self.conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        register_vector(self.conn)

        self.conn.execute(f"DROP TABLE IF EXISTS {self.table_name}")
        self.conn.execute(
            f"""
            CREATE TABLE {self.table_name} (
                row_idx INT PRIMARY KEY,
                chunk_id TEXT NOT NULL,
                company TEXT NOT NULL,
                document TEXT NOT NULL,
                page INT NOT NULL,
                content_type TEXT NOT NULL,
                content TEXT NOT NULL,
                embedding vector({dim}) NOT NULL,
                tsv tsvector GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
            )
            """
        )

        with self.conn.cursor() as cur:
            cur.executemany(
                f"""
                INSERT INTO {self.table_name}
                    (row_idx, chunk_id, company, document, page, content_type, content, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                """,
                [
                    (
                        idx,
                        c["chunk_id"],
                        c["company"],
                        c["document"],
                        c["page"],
                        c["content_type"],
                        c["content"],
                        vec,
                    )
                    for idx, (c, vec) in enumerate(zip(chunks, embeddings))
                ],
            )

        self.conn.execute(
            f"CREATE INDEX ON {self.table_name} USING hnsw (embedding vector_cosine_ops)"
        )
        self.conn.execute(f"CREATE INDEX ON {self.table_name} USING gin (tsv)")

        return {
            "store": self.name,
            "table": self.table_name,
            "index_time_s": round(time.perf_counter() - t0, 3),
        }

    def search_dense(self, query_vec: np.ndarray, top_k: int = 20) -> list[tuple[int, float]]:
        rows = self.conn.execute(
            f"""
            SELECT row_idx, 1 - (embedding <=> %s::vector) AS sim
            FROM {self.table_name}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (query_vec, query_vec, top_k),
        ).fetchall()
        return [(int(r[0]), float(r[1])) for r in rows]

    def search_keyword(self, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        rows = self.conn.execute(
            f"""
            SELECT row_idx, ts_rank_cd(tsv, websearch_to_tsquery('english', %s)) AS rank
            FROM {self.table_name}
            WHERE tsv @@ websearch_to_tsquery('english', %s)
            ORDER BY rank DESC
            LIMIT %s
            """,
            (query, query, top_k),
        ).fetchall()
        return [(int(r[0]), float(r[1])) for r in rows]


STORE_CHOICES = ["numpy", "sqlite", "pgvector"]


def create_store(store_name: str, database_url: str = DEFAULT_PG_URL) -> BaseStore:
    if store_name == "numpy":
        return NumpyStore()
    if store_name == "sqlite":
        return SQLiteStore()
    if store_name == "pgvector":
        return PgVectorStore(database_url=database_url)
    raise ValueError(f"Unknown store '{store_name}'. Choices: {STORE_CHOICES}")
