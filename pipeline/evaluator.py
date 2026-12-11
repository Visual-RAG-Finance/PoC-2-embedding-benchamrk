"""
Evaluation Metrics, Isolated Peak Memory Monitor, Optional qwen3:8b Generation,
and Leaderboard Markdown Reporter.

Metric Definitions:
  1. Chunk-based metrics (prefixed `chunk_*`, with legacy aliases retained):
     Evaluated directly over the ranked chunk list (multiple chunks may share a page).
  2. Page-based metrics (prefixed `page_*`):
     Evaluated after collapsing duplicate pages using the documented rule
     `first_occurrence_max_score`: retain the first (highest-ranked) occurrence
     of each unique `page_id` (`<document_stem>::p<page>`), preserving relative order.
     Reported across answerable queries (Q01-Q20):
       - page_hit1               : 1.0 if rank-1 unique page is a target page
       - page_hit5               : 1.0 if any target page appears in top-5 unique pages
       - page_mrr5               : 1 / page_first_rank if <= 5 else 0.0
       - page_recall5            : |top5_unique_pages ∩ target_pages| / |target_pages|
       - page_complete_coverage5 : 1.0 if all target pages appear in top-5 unique pages
  3. Out-of-scope queries (Q21-Q24, where expected_page_ids is empty):
     Evaluated strictly separately from Q01-Q20.
"""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import requests

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"
PAGE_COLLAPSE_RULE = "first_occurrence_max_score"


class PeakMemoryMonitor:
    """Polls process RSS RAM (GB) and CUDA peak VRAM (GB)."""

    def __init__(self, interval_s: float = 0.05):
        self.interval_s = interval_s
        self.process = psutil.Process(os.getpid())
        self.peak_rss_bytes = 0
        self._stop = threading.Event()
        self._thread = None

    def _poll(self):
        while not self._stop.is_set():
            rss = self.process.memory_info().rss
            if rss > self.peak_rss_bytes:
                self.peak_rss_bytes = rss
            time.sleep(self.interval_s)

    def __enter__(self):
        self.peak_rss_bytes = self.process.memory_info().rss
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except ImportError:
            pass
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        rss = self.process.memory_info().rss
        if rss > self.peak_rss_bytes:
            self.peak_rss_bytes = rss

    @property
    def peak_ram_gb(self) -> float:
        return round(self.peak_rss_bytes / (1024 ** 3), 3)

    @property
    def peak_vram_gb(self) -> float:
        try:
            import torch

            if torch.cuda.is_available():
                return round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        except ImportError:
            pass
        return 0.0


def get_query_text(query_item: dict) -> str:
    return query_item.get("question") or query_item.get("query") or ""


def get_expected_page_ids(query_item: dict) -> set[str]:
    """Support both 'expected_page_ids' ('<stem>::p<page>') and legacy 'expected_document'+'expected_pages'."""
    if "expected_page_ids" in query_item:
        return set(query_item["expected_page_ids"])
    doc = query_item.get("expected_document")
    pages = query_item.get("expected_pages", [])
    if doc and pages:
        stem = Path(doc).stem
        return {f"{stem}::p{p}" for p in pages}
    return set()


def make_page_id(chunk: dict) -> str:
    return f"{Path(chunk['document']).stem}::p{chunk['page']}"


def collapse_ranked_pages(ranked_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Collapse duplicate page hits from a chunk-ranked list into unique ranked pages.

    Rule (`first_occurrence_max_score`): Because `ranked_results` is ordered from
    highest to lowest score, keep the first appearance of each unique `page_id`
    and assign sequential 1-based `page_rank` values.
    """
    seen_pages: set[str] = set()
    unique_pages: list[dict[str, Any]] = []
    for item in ranked_results:
        pid = item["page_id"]
        if pid in seen_pages:
            continue
        seen_pages.add(pid)
        page_entry: dict[str, Any] = {
            "page_rank": len(unique_pages) + 1,
            "page_id": pid,
            "document": item["document"],
            "best_chunk_id": item["chunk_id"],
            "best_chunk_rank": item["rank"],
            "score": item["score"],
        }
        if "raw_score" in item:
            page_entry["raw_score"] = item["raw_score"]
        unique_pages.append(page_entry)
    return unique_pages


def grade_query(
    chunks: list[dict],
    query_item: dict,
    ranked_hits: list[tuple[int, float]] | list[tuple[int, float, float]],
    latency_ms: float,
    timing_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Grade a single query and persist complete ranked chunk + collapsed page results.

    Accepts ranked_hits as either (chunk_idx, score) or (chunk_idx, score, raw_score).
    """
    expected_page_ids = get_expected_page_ids(query_item)
    is_answerable = len(expected_page_ids) > 0
    expected_stems = {pid.split("::p")[0] for pid in expected_page_ids}

    ranked_results: list[dict[str, Any]] = []
    for rank, hit in enumerate(ranked_hits, start=1):
        idx = hit[0]
        score = float(hit[1])
        c = chunks[idx]
        entry: dict[str, Any] = {
            "rank": rank,
            "chunk_id": c["chunk_id"],
            "document": c["document"],
            "page_id": make_page_id(c),
            "score": round(score, 6),
        }
        if len(hit) >= 3:
            entry["raw_score"] = round(float(hit[2]), 6)
        ranked_results.append(entry)

    ranked_pages = collapse_ranked_pages(ranked_results)

    # 1. Chunk-based metrics (multiple chunks from the same page occupy separate ranks)
    chunk_first_rank: int | None = None
    if is_answerable:
        for item in ranked_results:
            if item["page_id"] in expected_page_ids:
                chunk_first_rank = item["rank"]
                break

    chunk_hit1 = 1.0 if (chunk_first_rank == 1) else 0.0
    chunk_hit5 = 1.0 if (chunk_first_rank is not None and chunk_first_rank <= 5) else 0.0
    chunk_hit20 = 1.0 if (chunk_first_rank is not None and chunk_first_rank <= 20) else 0.0
    chunk_mrr5 = (1.0 / chunk_first_rank) if (chunk_first_rank is not None and chunk_first_rank <= 5) else 0.0
    chunk_mrr10 = (1.0 / chunk_first_rank) if (chunk_first_rank is not None and chunk_first_rank <= 10) else 0.0

    # 2. Page-based metrics (evaluated after first_occurrence_max_score deduplication)
    page_first_rank: int | None = None
    page_hit1 = 0.0
    page_hit5 = 0.0
    page_mrr5 = 0.0
    page_recall5 = 0.0
    page_complete_coverage5 = 0.0
    if is_answerable:
        for p_item in ranked_pages:
            if p_item["page_id"] in expected_page_ids:
                page_first_rank = p_item["page_rank"]
                break
        top5_page_ids = {p["page_id"] for p in ranked_pages[:5]}
        matched_top5 = top5_page_ids & expected_page_ids
        page_hit1 = 1.0 if (page_first_rank == 1) else 0.0
        page_hit5 = 1.0 if (page_first_rank is not None and page_first_rank <= 5) else 0.0
        page_mrr5 = (1.0 / page_first_rank) if (page_first_rank is not None and page_first_rank <= 5) else 0.0
        page_recall5 = len(matched_top5) / len(expected_page_ids)
        page_complete_coverage5 = 1.0 if expected_page_ids.issubset(top5_page_ids) else 0.0

    top1_chunk = chunks[ranked_hits[0][0]] if ranked_hits else None
    top1_score = round(float(ranked_hits[0][1]), 6) if ranked_hits else None
    top1_raw_score = (
        round(float(ranked_hits[0][2]), 6)
        if (ranked_hits and len(ranked_hits[0]) >= 3)
        else None
    )
    top1_stem = Path(top1_chunk["document"]).stem if top1_chunk else None
    expected_company = query_item.get("expected_company")

    if expected_company:
        doc_match_top1 = 1.0 if (top1_chunk and top1_chunk["company"] == expected_company) else 0.0
    else:
        doc_match_top1 = 1.0 if (top1_stem and top1_stem in expected_stems) else 0.0

    record: dict[str, Any] = {
        "id": query_item["id"],
        "category": query_item["category"],
        "query": get_query_text(query_item),
        "is_answerable": is_answerable,
        "expected_page_ids": sorted(expected_page_ids),
        # Explicit chunk-based metrics
        "chunk_first_rank": chunk_first_rank,
        "chunk_hit1": chunk_hit1,
        "chunk_hit5": chunk_hit5,
        "chunk_hit20": chunk_hit20,
        "chunk_mrr5": round(chunk_mrr5, 6),
        "chunk_mrr10": round(chunk_mrr10, 6),
        # Explicit page-based metrics (collapsed by first_occurrence_max_score)
        "page_collapse_rule": PAGE_COLLAPSE_RULE,
        "page_first_rank": page_first_rank,
        "page_hit1": page_hit1,
        "page_hit5": page_hit5,
        "page_mrr5": round(page_mrr5, 6),
        "page_recall5": round(page_recall5, 6),
        "page_complete_coverage5": page_complete_coverage5,
        # Legacy aliases (explicitly chunk-based; preserved for backward compatibility)
        "first_rank": chunk_first_rank,
        "recall1": chunk_hit1,
        "recall5": chunk_hit5,
        "recall20": chunk_hit20,
        "mrr10": round(chunk_mrr10, 6),
        # Top-1 & diagnostics
        "zero_hit": 1.0 if len(ranked_hits) == 0 else 0.0,
        "top1_company": top1_chunk["company"] if top1_chunk else None,
        "top1_page_id": make_page_id(top1_chunk) if top1_chunk else None,
        "top1_score": top1_score,
        "top1_raw_score": top1_raw_score,
        "co1": doc_match_top1,
        "latency_ms": round(latency_ms, 2),
        "timing_meta": timing_meta or {},
        # Complete ranked lists
        "ranked_results": ranked_results,
        "ranked_pages": ranked_pages,
    }
    return record


def summarize_experiment(records: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Aggregate chunk-based and page-based metrics across answerable queries (Q01-Q20),
    and report out-of-scope queries (Q21-Q24) strictly separately.
    """
    answerable = [r for r in records if r["is_answerable"]]
    unanswerable = [r for r in records if not r["is_answerable"]]

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in answerable:
        grouped[r["category"]].append(r)
    grouped["OVERALL"] = answerable

    by_category: dict[str, dict[str, Any]] = {}
    for cat, rows in grouped.items():
        if not rows:
            continue
        lats = [r["latency_ms"] for r in rows]
        by_category[cat] = {
            "n": len(rows),
            # Chunk-based metrics (explicitly labelled)
            "chunk_hit1": round(float(np.mean([r["chunk_hit1"] for r in rows])), 4),
            "chunk_hit5": round(float(np.mean([r["chunk_hit5"] for r in rows])), 4),
            "chunk_hit20": round(float(np.mean([r["chunk_hit20"] for r in rows])), 4),
            "chunk_mrr5": round(float(np.mean([r["chunk_mrr5"] for r in rows])), 4),
            "chunk_mrr10": round(float(np.mean([r["chunk_mrr10"] for r in rows])), 4),
            # Page-based metrics (deduplicated via first_occurrence_max_score)
            "page_hit1": round(float(np.mean([r["page_hit1"] for r in rows])), 4),
            "page_hit5": round(float(np.mean([r["page_hit5"] for r in rows])), 4),
            "page_mrr5": round(float(np.mean([r["page_mrr5"] for r in rows])), 4),
            "page_mean_recall5": round(float(np.mean([r["page_recall5"] for r in rows])), 4),
            "page_complete_coverage5": round(
                float(np.mean([r["page_complete_coverage5"] for r in rows])), 4
            ),
            # Legacy chunk-based aliases
            "recall1": round(float(np.mean([r["chunk_hit1"] for r in rows])), 4),
            "recall5": round(float(np.mean([r["chunk_hit5"] for r in rows])), 4),
            "recall20": round(float(np.mean([r["chunk_hit20"] for r in rows])), 4),
            "mrr10": round(float(np.mean([r["chunk_mrr10"] for r in rows])), 4),
            # Shared diagnostics
            "co1": round(float(np.mean([r["co1"] for r in rows])), 4),
            "zero_pct": round(float(np.mean([r["zero_hit"] for r in rows])) * 100, 1),
            "avg_ms": round(float(np.mean(lats)), 1),
            "p95_ms": round(float(np.percentile(lats, 95)), 1),
        }

    # Out-of-scope (Q21-Q24) evaluated strictly separately from answerable queries
    oos_summary = None
    score_sep = None
    if unanswerable:
        ans_scores = [r["top1_score"] for r in answerable if r["top1_score"] is not None]
        unans_scores = [r["top1_score"] for r in unanswerable if r["top1_score"] is not None]
        oos_lats = [r["latency_ms"] for r in unanswerable]
        score_sep = {
            "n_unanswerable": len(unanswerable),
            "answerable_top1_min": min(ans_scores) if ans_scores else None,
            "answerable_top1_median": round(float(np.median(ans_scores)), 4) if ans_scores else None,
            "unanswerable_top1_max": max(unans_scores) if unans_scores else None,
            "unanswerable_top1_median": round(float(np.median(unans_scores)), 4) if unans_scores else None,
        }
        oos_summary = {
            "n": len(unanswerable),
            "query_ids": [r["id"] for r in unanswerable],
            "avg_ms": round(float(np.mean(oos_lats)), 1),
            "p95_ms": round(float(np.percentile(oos_lats, 95)), 1),
            "score_separation": score_sep,
            "per_query": [
                {
                    "id": r["id"],
                    "category": r["category"],
                    "top1_page_id": r["top1_page_id"],
                    "top1_score": r["top1_score"],
                    "top1_raw_score": r.get("top1_raw_score"),
                    "latency_ms": r["latency_ms"],
                }
                for r in unanswerable
            ],
        }

    return {
        "page_collapse_rule": PAGE_COLLAPSE_RULE,
        "answerable_count": len(answerable),
        "unanswerable_count": len(unanswerable),
        "by_category": by_category,
        "out_of_scope": oos_summary,
        "not_covered_scores": score_sep,
    }


def generate_answer_ollama(query: str, top5_chunks: list[dict], model: str = "qwen3:8b") -> tuple[str, float]:
    """Optional Stage-6 evidence-only generation using local Ollama (Qwen3 thinking OFF)."""
    # Reverse order so Rank #1 sits closest to the question (PremAI recency-bias rule)
    ordered = list(reversed(top5_chunks))
    context = "\n\n---\n\n".join(f"[{c['chunk_id']}]\n{c['content']}" for c in ordered)
    prompt = (
        "Answer ONLY from the provided financial evidence below. "
        "Cite the exact chunk IDs you used in square brackets. "
        "Include exact numbers, units, and reporting period. "
        "If the evidence does not answer the question, reply ONLY: NOT_COVERED\n\n"
        f"<evidence>\n{context}\n</evidence>\n\nQuestion: {query}\nAnswer:"
    )
    t0 = time.perf_counter()
    resp = requests.post(
        OLLAMA_CHAT_URL,
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.0, "num_ctx": 4096},
        },
        timeout=300,
    )
    resp.raise_for_status()
    answer = resp.json()["message"]["content"].strip()
    return answer, round((time.perf_counter() - t0) * 1000, 1)


def append_leaderboard_markdown(results_dir: Path, row: dict) -> Path:
    """Append one experiment result row to results/experiments_summary.md."""
    md_path = results_dir / "experiments_summary.md"
    header = (
        "# Modular RAG Experiment Leaderboard\n\n"
        "| Experiment | Chunker | Embedder | Store | Retriever | Reranker | Chunks | "
        "Chunk Hit@1 | Chunk Hit@5 | Page Hit@5 | Page MRR@5 | Page Recall@5 | Co@1 | Avg ms | Peak RAM (GB) |\n"
        "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | "
        "---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    )
    if not md_path.exists():
        md_path.write_text(header, encoding="utf-8")

    o = row["overall"]
    line = (
        f"| `{row['exp_id']}` | `{row['chunker']}` | `{row['embedder']}` | `{row['store']}` | "
        f"`{row['retriever']}` | `{row['reranker']}` | {row['n_chunks']} | "
        f"{o.get('chunk_hit1', o['recall1']):.2f} | {o.get('chunk_hit5', o['recall5']):.2f} | "
        f"{o.get('page_hit5', 0.0):.2f} | {o.get('page_mrr5', 0.0):.2f} | "
        f"{o.get('page_mean_recall5', 0.0):.2f} | {o['co1']:.2f} | "
        f"{o['avg_ms']:.1f} | {row['peak_ram_gb']:.2f} |\n"
    )
    with md_path.open("a", encoding="utf-8") as f:
        f.write(line)
    return md_path
