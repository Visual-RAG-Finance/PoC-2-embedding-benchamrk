"""
Stage 4: Swappable Cross-Encoder Rerankers

Competitors:
  - none              : Pass-through Stage-1 order (0 ms overhead)
  - bge_reranker_512  : BAAI/bge-reranker-v2-m3 with max_length=512 (fast CPU, fp16 on GPU)
  - bge_reranker_full : BAAI/bge-reranker-v2-m3 without 512 cap (full table length)
  - minilm_reranker   : cross-encoder/ms-marco-MiniLM-L-6-v2 (tiny 22M fast CPU English baseline)
"""

import math

RERANKER_CHOICES = ["none", "bge_reranker_512", "bge_reranker_full", "minilm_reranker"]


def sigmoid(x: float) -> float:
    """Convert raw Cross-Encoder logit into normalized [0.0, 1.0] relevance probability."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class BaseReranker:
    name: str

    def rerank(
        self,
        query: str,
        candidates: list[tuple[int, float]],
        chunks: list[dict],
        batch_size: int = 8,
    ) -> list[tuple[int, float]]:
        raise NotImplementedError


class NoOpReranker(BaseReranker):
    name = "none"

    def rerank(self, query, candidates, chunks, batch_size=8):
        return candidates


class CrossEncoderReranker(BaseReranker):
    def __init__(self, name: str, model_id: str, device: str = "cpu", max_length: int | None = None):
        import torch
        from sentence_transformers import CrossEncoder

        self.name = name
        self.model_id = model_id
        self.device = device
        self.max_length = max_length
        kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
        init_args = {"device": device, "model_kwargs": kwargs}
        if max_length is not None:
            init_args["max_length"] = max_length
        self.model = CrossEncoder(model_id, **init_args)

    def rerank(
        self,
        query: str,
        candidates: list[tuple[int, float]],
        chunks: list[dict],
        batch_size: int = 8,
    ) -> list[tuple[int, float]]:
        if not candidates:
            return []
        pairs = [(query, chunks[idx]["content"]) for idx, _ in candidates]
        scores = self.model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        # CrossEncoder in sentence-transformers v3+ already applies Sigmoid for bge-reranker-v2-m3
        # (outputs [0.0, 1.0]). Apply sigmoid only if raw logits outside [0, 1] are returned.
        raw = [float(s) for s in scores]
        needs_sigmoid = any(s < 0.0 or s > 1.0 for s in raw)
        rescored = [
            (candidates[i][0], sigmoid(raw[i]) if needs_sigmoid else raw[i])
            for i in range(len(candidates))
        ]
        return sorted(rescored, key=lambda x: x[1], reverse=True)


def create_reranker(reranker_name: str, device: str = "cpu") -> BaseReranker:
    if reranker_name == "none":
        return NoOpReranker()
    if reranker_name == "bge_reranker_512":
        return CrossEncoderReranker(
            "bge_reranker_512", "BAAI/bge-reranker-v2-m3", device=device, max_length=512
        )
    if reranker_name == "bge_reranker_full":
        return CrossEncoderReranker(
            "bge_reranker_full", "BAAI/bge-reranker-v2-m3", device=device, max_length=None
        )
    if reranker_name == "minilm_reranker":
        return CrossEncoderReranker(
            "minilm_reranker", "cross-encoder/ms-marco-MiniLM-L-6-v2", device=device, max_length=512
        )
    raise ValueError(f"Unknown reranker '{reranker_name}'. Choices: {RERANKER_CHOICES}")
