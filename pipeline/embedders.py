"""
Stage 2: Swappable Local Embedding Models (100% On-Premise)

Competitors:
  - ollama_bge_m3 : bge-m3:latest via local Ollama (/api/embed), 1024d, 8192 tokens
  - st_bge_m3     : BAAI/bge-m3 via sentence-transformers, 1024d, 8192 tokens
  - st_bge_small  : BAAI/bge-small-en-v1.5 via sentence-transformers, 384d, 512 tokens
  - st_minilm     : all-MiniLM-L6-v2 via sentence-transformers, 384d, 256 tokens
  - st_e5_base    : intfloat/multilingual-e5-base (query:/passage:), 768d, 512 tokens
"""

import time
from pathlib import Path

import numpy as np
import requests

PROJECT_DIR = Path(__file__).resolve().parent.parent
CACHE_DIR = PROJECT_DIR / "data" / "cache"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"


def l2_normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.clip(norms, 1e-12, None)


class BaseEmbedder:
    name: str
    dim: int

    def embed_passages(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        raise NotImplementedError

    def embed_query(self, query: str) -> np.ndarray:
        raise NotImplementedError


class OllamaEmbedder(BaseEmbedder):
    def __init__(self, name: str, model_tag: str, dim: int):
        self.name = name
        self.model_tag = model_tag
        self.dim = dim

    def _call(self, texts: list[str]) -> np.ndarray:
        resp = requests.post(
            OLLAMA_EMBED_URL,
            json={"model": self.model_tag, "input": texts},
            timeout=180,
        )
        resp.raise_for_status()
        arr = np.asarray(resp.json()["embeddings"], dtype=np.float32)
        return l2_normalize(arr)

    def embed_passages(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        batches = []
        total_batches = (len(texts) + batch_size - 1) // batch_size
        t_start = time.perf_counter()
        for b_idx, i in enumerate(range(0, len(texts), batch_size), start=1):
            batches.append(self._call(texts[i : i + batch_size]))
            if b_idx == 1 or b_idx % 5 == 0 or b_idx == total_batches:
                elapsed = time.perf_counter() - t_start
                print(
                    f"      [Ollama {self.model_tag}] batch {b_idx}/{total_batches} "
                    f"({min(i + batch_size, len(texts))}/{len(texts)} chunks, {elapsed:.1f}s)",
                    flush=True,
                )
        return np.vstack(batches).astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self._call([query])[0]


class SentenceTransformerEmbedder(BaseEmbedder):
    def __init__(
        self,
        name: str,
        model_id: str,
        dim: int,
        device: str = "cpu",
        query_prefix: str = "",
        passage_prefix: str = "",
    ):
        import torch
        from sentence_transformers import SentenceTransformer

        self.name = name
        self.model_id = model_id
        self.dim = dim
        self.device = device
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
        self.model = SentenceTransformer(model_id, device=device, model_kwargs=kwargs)

    def embed_passages(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        prefixed = [self.passage_prefix + t for t in texts] if self.passage_prefix else texts
        arr = self.model.encode(
            prefixed,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        return np.asarray(arr, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        arr = self.model.encode(
            [self.query_prefix + query],
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(arr[0], dtype=np.float32)


def create_embedder(embedder_name: str, device: str = "cpu") -> BaseEmbedder:
    if embedder_name == "ollama_bge_m3":
        return OllamaEmbedder("ollama_bge_m3", "bge-m3:latest", dim=1024)
    if embedder_name == "st_bge_m3":
        return SentenceTransformerEmbedder("st_bge_m3", "BAAI/bge-m3", dim=1024, device=device)
    if embedder_name == "st_bge_small":
        return SentenceTransformerEmbedder("st_bge_small", "BAAI/bge-small-en-v1.5", dim=384, device=device)
    if embedder_name == "st_minilm":
        return SentenceTransformerEmbedder("st_minilm", "all-MiniLM-L6-v2", dim=384, device=device)
    if embedder_name == "st_e5_base":
        return SentenceTransformerEmbedder(
            "st_e5_base",
            "intfloat/multilingual-e5-base",
            dim=768,
            device=device,
            query_prefix="query: ",
            passage_prefix="passage: ",
        )
    raise ValueError(
        f"Unknown embedder '{embedder_name}'. Choices: "
        "['ollama_bge_m3', 'st_bge_m3', 'st_bge_small', 'st_minilm', 'st_e5_base']"
    )


EMBEDDER_CHOICES = ["ollama_bge_m3", "st_bge_m3", "st_bge_small", "st_minilm", "st_e5_base"]


def load_or_build_embeddings(
    chunker_name: str,
    embedder: BaseEmbedder,
    chunks: list[dict],
    batch_size: int = 16,
    force_rebuild: bool = False,
) -> tuple[np.ndarray, dict]:
    """Load cached embeddings or compute and cache them in data/cache/."""
    # Fast reuse of existing data/embeddings.npy for fixed_v1 + ollama_bge_m3
    legacy_npy = PROJECT_DIR / "data" / "embeddings.npy"
    if (
        chunker_name == "fixed_v1"
        and embedder.name == "ollama_bge_m3"
        and not force_rebuild
        and legacy_npy.exists()
    ):
        arr = l2_normalize(np.load(legacy_npy).astype(np.float32))
        if arr.shape[0] == len(chunks):
            return arr, {"cached": True, "source": str(legacy_npy), "encode_time_s": 0.0}

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_npy = CACHE_DIR / f"emb_{chunker_name}__{embedder.name}.npy"
    if cache_npy.exists() and not force_rebuild:
        arr = l2_normalize(np.load(cache_npy).astype(np.float32))
        if arr.shape[0] == len(chunks):
            return arr, {"cached": True, "source": str(cache_npy), "encode_time_s": 0.0}

    t0 = time.perf_counter()
    texts = [c["content"] for c in chunks]
    arr = embedder.embed_passages(texts, batch_size=batch_size)
    dt = time.perf_counter() - t0
    np.save(cache_npy, arr)
    return arr, {
        "cached": False,
        "source": str(cache_npy),
        "encode_time_s": round(dt, 2),
        "chunks_per_sec": round(len(chunks) / max(dt, 1e-6), 2),
    }
