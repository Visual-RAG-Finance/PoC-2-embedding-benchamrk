"""
Lightweight unit tests for Story 2 benchmark reproducibility guarantees.

Runs in < 2 seconds on CPU with zero model downloads or full benchmark runs.
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.chunkers import load_or_build_chunks_with_meta
from pipeline.embedders import BaseEmbedder, load_or_build_embeddings
from pipeline.evaluator import (
    PAGE_COLLAPSE_RULE,
    collapse_ranked_pages,
    grade_query,
    summarize_experiment,
)
from pipeline.provenance import (
    collect_run_provenance,
    compute_corpus_fingerprint,
)
from pipeline.rerankers import convert_reranker_scores, sigmoid

PROJECT_DIR = Path(__file__).resolve().parent.parent


class DummyEmbedder(BaseEmbedder):
    def __init__(self, name: str = "dummy_emb", dim: int = 4):
        self.name = name
        self.model_id = f"{name}:v1"
        self.dim = dim
        self.calls = 0

    def embed_passages(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        self.calls += 1
        vecs = np.ones((len(texts), self.dim), dtype=np.float32)
        return vecs / np.linalg.norm(vecs, axis=-1, keepdims=True)

    def embed_query(self, query: str) -> np.ndarray:
        return np.ones(self.dim, dtype=np.float32) / math.sqrt(self.dim)


class TestReproducibility(unittest.TestCase):
    def test_explicit_reranker_score_conversion_never_guesses_from_range(self):
        # Logits that happen to fall inside [0.0, 1.0] must STILL receive sigmoid
        # when score_mode == 'raw_logit_sigmoid'.
        logits_in_unit_interval = [0.0, 0.25, 0.8]
        converted = convert_reranker_scores(logits_in_unit_interval, "raw_logit_sigmoid")
        expected = [sigmoid(x) for x in logits_in_unit_interval]
        self.assertEqual(converted, expected)
        self.assertAlmostEqual(converted[0], 0.5, places=6)
        self.assertNotAlmostEqual(converted[0], 0.0, places=3)

        # Already-probability mode passes through untouched.
        probs = [0.1, 0.9]
        self.assertEqual(convert_reranker_scores(probs, "already_probability"), probs)

        # Invalid score_mode fails fast.
        with self.assertRaises(ValueError):
            convert_reranker_scores([0.5], "auto_guess")

    def test_complete_rankings_and_page_collapse_metrics(self):
        chunks = [
            {"chunk_id": "c0", "document": "DocA.pdf", "company": "DocA", "page": 1, "content": "a"},
            {"chunk_id": "c1", "document": "DocA.pdf", "company": "DocA", "page": 1, "content": "b"},
            {"chunk_id": "c2", "document": "DocA.pdf", "company": "DocA", "page": 1, "content": "c"},
            {"chunk_id": "c3", "document": "DocA.pdf", "company": "DocA", "page": 2, "content": "d"},
            {"chunk_id": "c4", "document": "DocA.pdf", "company": "DocA", "page": 2, "content": "e"},
            {"chunk_id": "c5", "document": "DocA.pdf", "company": "DocA", "page": 14, "content": "target 1"},
            {"chunk_id": "c6", "document": "DocA.pdf", "company": "DocA", "page": 18, "content": "target 2"},
        ]
        # Ranked chunks: 3 duplicates of p1, 2 duplicates of p2, then target p14 at chunk rank 6, p18 at rank 7
        ranked_hits = [
            (0, 0.95, 2.94),
            (1, 0.90, 2.20),
            (2, 0.85, 1.73),
            (3, 0.80, 1.39),
            (4, 0.75, 1.10),
            (5, 0.70, 0.85),
            (6, 0.65, 0.62),
        ]
        q_multi = {
            "id": "Q02",
            "category": "digital_prose",
            "question": "Multi-page target question?",
            "expected_page_ids": ["DocA::p14", "DocA::p18"],
        }
        q_oos = {
            "id": "Q21",
            "category": "out_of_scope",
            "question": "Out of scope?",
            "expected_page_ids": [],
        }

        rec_multi = grade_query(chunks, q_multi, ranked_hits, latency_ms=12.5)
        rec_oos = grade_query(chunks, q_oos, ranked_hits[:2], latency_ms=5.0)

        # Complete ranked results preserved with all required fields
        self.assertEqual(len(rec_multi["ranked_results"]), 7)
        for rank, item in enumerate(rec_multi["ranked_results"], start=1):
            self.assertEqual(item["rank"], rank)
            for key in ("chunk_id", "document", "page_id", "score", "raw_score"):
                self.assertIn(key, item)

        # Chunk-based: first target is at chunk rank 6 -> chunk_hit5 == 0.0
        self.assertEqual(rec_multi["chunk_first_rank"], 6)
        self.assertEqual(rec_multi["chunk_hit5"], 0.0)

        # Page-based (collapsed): p1 (#1), p2 (#2), p14 (#3), p18 (#4)
        self.assertEqual(rec_multi["page_collapse_rule"], PAGE_COLLAPSE_RULE)
        self.assertEqual(rec_multi["page_first_rank"], 3)
        self.assertEqual(rec_multi["page_hit1"], 0.0)
        self.assertEqual(rec_multi["page_hit5"], 1.0)
        self.assertAlmostEqual(rec_multi["page_mrr5"], 1.0 / 3.0, places=5)
        self.assertEqual(rec_multi["page_recall5"], 1.0)
        self.assertEqual(rec_multi["page_complete_coverage5"], 1.0)

        # Partial multi-page coverage check (only 1 of 2 target pages in top-5 unique pages)
        rec_partial = grade_query(chunks, q_multi, ranked_hits[:6], latency_ms=10.0)
        self.assertEqual(rec_partial["page_hit5"], 1.0)
        self.assertEqual(rec_partial["page_recall5"], 0.5)
        self.assertEqual(rec_partial["page_complete_coverage5"], 0.0)

        # Summary must keep Q21-Q24 strictly separate from answerable OVERALL
        summary = summarize_experiment([rec_multi, rec_oos])
        self.assertEqual(summary["answerable_count"], 1)
        self.assertEqual(summary["unanswerable_count"], 1)
        self.assertEqual(summary["by_category"]["OVERALL"]["n"], 1)
        self.assertEqual(summary["out_of_scope"]["n"], 1)
        self.assertEqual(summary["out_of_scope"]["query_ids"], ["Q21"])

    def test_corpus_fingerprint_prevents_silent_cache_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            extracted_dir = tmp_path / "extracted"
            cache_dir = tmp_path / "cache"
            pdf_dir = tmp_path / "pdfs"
            extracted_dir.mkdir()
            pdf_dir.mkdir()

            doc_file = extracted_dir / "SampleDoc.json"
            doc_file.write_text(
                json.dumps({
                    "document": "SampleDoc.pdf",
                    "pages": [{"page": 1, "text": "Revenue was $1,000 million in FY2024.", "tables": []}],
                }),
                encoding="utf-8",
            )

            chunks_1, meta_1 = load_or_build_chunks_with_meta(
                "recursive_500t", extracted_dir=extracted_dir, cache_dir=cache_dir, pdf_dir=pdf_dir
            )
            self.assertFalse(meta_1["cached"])

            # Second load with identical corpus hits cache
            chunks_2, meta_2 = load_or_build_chunks_with_meta(
                "recursive_500t", extracted_dir=extracted_dir, cache_dir=cache_dir, pdf_dir=pdf_dir
            )
            self.assertTrue(meta_2["cached"])
            self.assertEqual(meta_1["corpus_fingerprint"], meta_2["corpus_fingerprint"])

            embedder = DummyEmbedder()
            _, emb_meta_1 = load_or_build_embeddings(
                "recursive_500t", embedder, chunks_1, cache_dir=cache_dir
            )
            self.assertFalse(emb_meta_1["cached"])
            self.assertEqual(embedder.calls, 1)

            _, emb_meta_2 = load_or_build_embeddings(
                "recursive_500t", embedder, chunks_2, cache_dir=cache_dir
            )
            self.assertTrue(emb_meta_2["cached"])
            self.assertEqual(embedder.calls, 1)

            # Mutate corpus -> same chunk count (1) but different content -> MUST NOT reuse cache
            doc_file.write_text(
                json.dumps({
                    "document": "SampleDoc.pdf",
                    "pages": [{"page": 1, "text": "Revenue was $2,500 million in FY2025.", "tables": []}],
                }),
                encoding="utf-8",
            )
            chunks_3, meta_3 = load_or_build_chunks_with_meta(
                "recursive_500t", extracted_dir=extracted_dir, cache_dir=cache_dir, pdf_dir=pdf_dir
            )
            self.assertFalse(meta_3["cached"])
            self.assertNotEqual(meta_1["corpus_fingerprint"], meta_3["corpus_fingerprint"])

            _, emb_meta_3 = load_or_build_embeddings(
                "recursive_500t", embedder, chunks_3, cache_dir=cache_dir
            )
            self.assertFalse(emb_meta_3["cached"])
            self.assertEqual(embedder.calls, 2)

    def test_workspace_provenance_integrity(self):
        prov = collect_run_provenance(
            repo_dir=PROJECT_DIR,
            extracted_dir=PROJECT_DIR / "data" / "extracted",
            pdf_dir=PROJECT_DIR / "data" / "raw_pdfs",
            queries_file=PROJECT_DIR / "data" / "test_queries.json",
            models={"embedder": "ollama_bge_m3", "reranker": "bge_reranker_512"},
            cache_status={"chunks_cached": False},
            command=["python", "run_story2_comparison.py"],
        )
        self.assertEqual(prov["corpus"]["extracted"]["count"], 7)
        self.assertEqual(prov["corpus"]["extracted"]["total_pages"], 450)
        self.assertEqual(prov["questions"]["total_questions"], 24)
        self.assertEqual(prov["questions"]["answerable_count"], 20)
        self.assertEqual(prov["questions"]["unanswerable_count"], 4)
        self.assertIn(
            prov["corpus"]["raw_pdfs"]["status"],
            ("raw_pdfs_missing", "hashed_pages_unverified", "verified"),
        )
        if prov["corpus"]["raw_pdfs"]["status"] != "raw_pdfs_missing":
            self.assertEqual(prov["corpus"]["raw_pdfs"]["count"], 7)
            for item in prov["corpus"]["raw_pdfs"]["files"]:
                self.assertEqual(len(item["sha256"]), 64)
        self.assertEqual(len(prov["questions"]["sha256"]), 64)
        self.assertEqual(len(prov["corpus_fingerprint"]), 64)


if __name__ == "__main__":
    unittest.main()
