"""
Stage 3: Swappable Search Strategies

Competitors:
  - dense      : Vector cosine similarity via active Store (numpy / sqlite / pgvector)
  - bm25_std   : Standalone Python Okapi BM25 (standard [a-z0-9]+ tokenizer)
  - bm25_fin   : Standalone Python Okapi BM25 (refined financial tokenizer: 4200, neg_4890, 10-k)
  - sql_fts    : Native database keyword search (SQLite FTS5 bm25() or PostgreSQL tsvector)
  - hybrid_rrf : Reciprocal Rank Fusion (k=60) combining dense + keyword (BM25-fin or SQL FTS)
"""

from collections import defaultdict

from pipeline.embedders import BaseEmbedder
from pipeline.stores import BaseStore, PythonBM25, tokenize_financial, tokenize_standard

RRF_K = 60
RETRIEVER_CHOICES = ["dense", "bm25_std", "bm25_fin", "sql_fts", "hybrid_rrf"]


def rrf_merge(
    dense_hits: list[tuple[int, float]],
    keyword_hits: list[tuple[int, float]],
    top_k: int = 20,
    k: int = RRF_K,
) -> list[tuple[int, float]]:
    fused: dict[int, float] = defaultdict(float)
    for rank, (idx, _) in enumerate(dense_hits, start=1):
        fused[idx] += 1.0 / (k + rank)
    for rank, (idx, _) in enumerate(keyword_hits, start=1):
        fused[idx] += 1.0 / (k + rank)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]


class RetrieverRunner:
    """Runs any of the 5 search strategies against a prepared Store + Embedder."""

    def __init__(self, chunks: list[dict], store: BaseStore, embedder: BaseEmbedder):
        self.store = store
        self.embedder = embedder
        texts = [c["content"] for c in chunks]
        self.bm25_std = PythonBM25(texts, tokenizer=tokenize_standard)
        self.bm25_fin = PythonBM25(texts, tokenizer=tokenize_financial)
        self._query_vec_cache: dict[str, object] = {}

    def _get_query_vec(self, query: str):
        if query not in self._query_vec_cache:
            self._query_vec_cache[query] = self.embedder.embed_query(query)
        return self._query_vec_cache[query]

    def search(self, strategy: str, query: str, top_k: int = 20) -> list[tuple[int, float]]:
        if strategy == "dense":
            return self.store.search_dense(self._get_query_vec(query), top_k=top_k)

        if strategy == "bm25_std":
            return self.bm25_std.search(query, top_k=top_k)

        if strategy == "bm25_fin":
            return self.bm25_fin.search(query, top_k=top_k)

        if strategy == "sql_fts":
            return self.store.search_keyword(query, top_k=top_k)

        if strategy == "hybrid_rrf":
            dense_hits = self.store.search_dense(self._get_query_vec(query), top_k=top_k)
            # Use native SQL FTS on sqlite/pgvector; refined financial BM25 on numpy
            kw_hits = (
                self.bm25_fin.search(query, top_k=top_k)
                if self.store.name == "numpy"
                else self.store.search_keyword(query, top_k=top_k)
            )
            return rrf_merge(dense_hits, kw_hits, top_k=top_k, k=RRF_K)

        raise ValueError(f"Unknown retriever '{strategy}'. Choices: {RETRIEVER_CHOICES}")
