"""
Stage 4: Swappable Cross-Encoder Rerankers

Competitors:
  - none              : Pass-through Stage-1 order (0 ms overhead)
  - bge_reranker_512  : BAAI/bge-reranker-v2-m3 with max_length=512 (fast CPU, fp16 on GPU)
  - bge_reranker_full : BAAI/bge-reranker-v2-m3 without 512 cap (full table length)
  - minilm_reranker   : cross-encoder/ms-marco-MiniLM-L-6-v2 (tiny 22M fast CPU English baseline)

Score Conversion Policy:
  Score conversion is strictly explicit per reranker configuration. We NEVER
  infer whether scores are logits or probabilities from their numeric range.
  CrossEncoder models are forced to emit raw logits via torch.nn.Identity()
  and converted deterministically with a single sigmoid into [0.0, 1.0].
"""

from __future__ import annotations

import inspect
import math

RERANKER_CHOICES = ["none", "bge_reranker_512", "bge_reranker_full", "minilm_reranker"]
VALID_SCORE_MODES = ("raw_logit_sigmoid", "already_probability")


def sigmoid(x: float) -> float:
    """Convert raw Cross-Encoder logit into normalized [0.0, 1.0] relevance probability."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def convert_reranker_scores(raw_scores: list[float], score_mode: str) -> list[float]:
    """
    Explicitly convert reranker outputs without guessing from numeric ranges.

    Modes:
      - 'raw_logit_sigmoid'  : Input is guaranteed to be raw logits; apply single sigmoid.
      - 'already_probability': Input is guaranteed to be calibrated [0, 1] probabilities; pass through.
    """
    if score_mode not in VALID_SCORE_MODES:
        raise ValueError(
            f"Unsupported score_mode '{score_mode}'. Must be one of {VALID_SCORE_MODES}."
        )
    if score_mode == "raw_logit_sigmoid":
        return [sigmoid(float(s)) for s in raw_scores]
    return [float(s) for s in raw_scores]


class BaseReranker:
    name: str
    model_id: str | None = None
    max_length: int | None = None
    score_mode: str = "pass_through"

    def score_conversion_metadata(self) -> dict:
        return {
            "reranker": self.name,
            "model_id": self.model_id,
            "max_length": self.max_length,
            "score_mode": self.score_mode,
        }

    def rerank_with_raw(
        self,
        query: str,
        candidates: list[tuple[int, float]],
        chunks: list[dict],
        batch_size: int = 8,
    ) -> list[tuple[int, float, float]]:
        """Return [(chunk_idx, normalized_score, raw_score), ...] sorted descending."""
        raise NotImplementedError

    def rerank(
        self,
        query: str,
        candidates: list[tuple[int, float]],
        chunks: list[dict],
        batch_size: int = 8,
    ) -> list[tuple[int, float]]:
        return [
            (idx, norm_score)
            for idx, norm_score, _ in self.rerank_with_raw(
                query, candidates, chunks, batch_size=batch_size
            )
        ]


class NoOpReranker(BaseReranker):
    name = "none"
    score_mode = "pass_through"

    def rerank_with_raw(self, query, candidates, chunks, batch_size=8):
        return [(idx, float(score), float(score)) for idx, score in candidates]


class CrossEncoderReranker(BaseReranker):
    def __init__(
        self,
        name: str,
        model_id: str,
        device: str = "cpu",
        max_length: int | None = None,
        score_mode: str = "raw_logit_sigmoid",
    ):
        import torch
        from sentence_transformers import CrossEncoder

        if score_mode not in VALID_SCORE_MODES:
            raise ValueError(
                f"Unsupported score_mode '{score_mode}'. Must be one of {VALID_SCORE_MODES}."
            )

        self.name = name
        self.model_id = model_id
        self.device = device
        self.max_length = max_length
        self.score_mode = score_mode
        self._identity_activation = torch.nn.Identity()

        kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
        init_args: dict = {"device": device, "model_kwargs": kwargs}
        if max_length is not None:
            init_args["max_length"] = max_length

        # Force raw logit output at model initialization when supported by sentence-transformers
        init_sig = inspect.signature(CrossEncoder.__init__)
        if score_mode == "raw_logit_sigmoid" and "default_activation_function" in init_sig.parameters:
            init_args["default_activation_function"] = self._identity_activation

        self.model = CrossEncoder(model_id, **init_args)
        self._predict_params = set(inspect.signature(self.model.predict).parameters)

    def _predict_raw(self, pairs: list[tuple[str, str]], batch_size: int) -> list[float]:
        predict_kwargs: dict = {
            "batch_size": batch_size,
            "show_progress_bar": False,
        }
        if self.score_mode == "raw_logit_sigmoid":
            if "activation_fct" in self._predict_params:
                predict_kwargs["activation_fct"] = self._identity_activation
            elif "activation_fn" in self._predict_params:
                predict_kwargs["activation_fn"] = self._identity_activation
            elif hasattr(self.model, "default_activation_function"):
                self.model.default_activation_function = self._identity_activation
            else:
                raise RuntimeError(
                    "Cannot guarantee raw-logit output from CrossEncoder.predict() in this "
                    "sentence-transformers version."
                )
        scores = self.model.predict(pairs, **predict_kwargs)
        return [float(s) for s in scores]

    def rerank_with_raw(
        self,
        query: str,
        candidates: list[tuple[int, float]],
        chunks: list[dict],
        batch_size: int = 8,
    ) -> list[tuple[int, float, float]]:
        if not candidates:
            return []
        pairs = [(query, chunks[idx]["content"]) for idx, _ in candidates]
        raw_scores = self._predict_raw(pairs, batch_size=batch_size)
        norm_scores = convert_reranker_scores(raw_scores, self.score_mode)
        rescored = [
            (candidates[i][0], norm_scores[i], raw_scores[i])
            for i in range(len(candidates))
        ]
        return sorted(rescored, key=lambda x: x[1], reverse=True)


def create_reranker(reranker_name: str, device: str = "cpu") -> BaseReranker:
    if reranker_name == "none":
        return NoOpReranker()
    if reranker_name == "bge_reranker_512":
        return CrossEncoderReranker(
            "bge_reranker_512",
            "BAAI/bge-reranker-v2-m3",
            device=device,
            max_length=512,
            score_mode="raw_logit_sigmoid",
        )
    if reranker_name == "bge_reranker_full":
        return CrossEncoderReranker(
            "bge_reranker_full",
            "BAAI/bge-reranker-v2-m3",
            device=device,
            max_length=None,
            score_mode="raw_logit_sigmoid",
        )
    if reranker_name == "minilm_reranker":
        return CrossEncoderReranker(
            "minilm_reranker",
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
            device=device,
            max_length=512,
            score_mode="raw_logit_sigmoid",
        )
    raise ValueError(f"Unknown reranker '{reranker_name}'. Choices: {RERANKER_CHOICES}")
