"""
Evaluation Metrics, Isolated Peak Memory Monitor, Optional qwen3:8b Generation,
and Leaderboard Markdown Reporter.
"""

import json
import os
import threading
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import psutil
import requests

OLLAMA_CHAT_URL = "http://localhost:11434/api/chat"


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


def grade_query(
    chunks: list[dict],
    query_item: dict,
    ranked_hits: list[tuple[int, float]],
    latency_ms: float,
) -> dict:
    expected_page_ids = get_expected_page_ids(query_item)
    is_answerable = len(expected_page_ids) > 0
    expected_stems = {pid.split("::p")[0] for pid in expected_page_ids}

    first_rank = None
    if is_answerable:
        for rank, (idx, _) in enumerate(ranked_hits, start=1):
            c = chunks[idx]
            chunk_pid = f"{Path(c['document']).stem}::p{c['page']}"
            if chunk_pid in expected_page_ids:
                first_rank = rank
                break

    top1_chunk = chunks[ranked_hits[0][0]] if ranked_hits else None
    top1_score = round(ranked_hits[0][1], 4) if ranked_hits else None
    top1_stem = Path(top1_chunk["document"]).stem if top1_chunk else None
    expected_company = query_item.get("expected_company")

    if expected_company:
        doc_match_top1 = 1.0 if (top1_chunk and top1_chunk["company"] == expected_company) else 0.0
    else:
        doc_match_top1 = 1.0 if (top1_stem and top1_stem in expected_stems) else 0.0

    return {
        "id": query_item["id"],
        "category": query_item["category"],
        "query": get_query_text(query_item),
        "is_answerable": is_answerable,
        "expected_page_ids": sorted(expected_page_ids),
        "first_rank": first_rank,
        "recall1": 1.0 if (first_rank == 1) else 0.0,
        "recall5": 1.0 if (first_rank is not None and first_rank <= 5) else 0.0,
        "recall20": 1.0 if (first_rank is not None and first_rank <= 20) else 0.0,
        "mrr10": (1.0 / first_rank) if (first_rank is not None and first_rank <= 10) else 0.0,
        "zero_hit": 1.0 if len(ranked_hits) == 0 else 0.0,
        "top1_company": top1_chunk["company"] if top1_chunk else None,
        "top1_page_id": f"{top1_stem}::p{top1_chunk['page']}" if top1_chunk else None,
        "top1_score": top1_score,
        "co1": doc_match_top1,
        "latency_ms": round(latency_ms, 2),
    }


def summarize_experiment(records: list[dict]) -> dict:
    answerable = [r for r in records if r["is_answerable"]]
    unanswerable = [r for r in records if not r["is_answerable"]]

    grouped: dict[str, list[dict]] = defaultdict(list)
    for r in answerable:
        grouped[r["category"]].append(r)
    grouped["OVERALL"] = answerable

    by_category = {}
    for cat, rows in grouped.items():
        lats = [r["latency_ms"] for r in rows]
        by_category[cat] = {
            "n": len(rows),
            "recall1": round(float(np.mean([r["recall1"] for r in rows])), 4),
            "recall5": round(float(np.mean([r["recall5"] for r in rows])), 4),
            "recall20": round(float(np.mean([r["recall20"] for r in rows])), 4),
            "mrr10": round(float(np.mean([r["mrr10"] for r in rows])), 4),
            "co1": round(float(np.mean([r["co1"] for r in rows])), 4),
            "zero_pct": round(float(np.mean([r["zero_hit"] for r in rows])) * 100, 1),
            "avg_ms": round(float(np.mean(lats)), 1),
            "p95_ms": round(float(np.percentile(lats, 95)), 1),
        }

    # NOT_COVERED score separation stats (if unanswerable queries exist)
    score_sep = None
    if unanswerable:
        ans_scores = [r["top1_score"] for r in answerable if r["top1_score"] is not None]
        unans_scores = [r["top1_score"] for r in unanswerable if r["top1_score"] is not None]
        score_sep = {
            "n_unanswerable": len(unanswerable),
            "answerable_top1_min": min(ans_scores) if ans_scores else None,
            "answerable_top1_median": round(float(np.median(ans_scores)), 4) if ans_scores else None,
            "unanswerable_top1_max": max(unans_scores) if unans_scores else None,
            "unanswerable_top1_median": round(float(np.median(unans_scores)), 4) if unans_scores else None,
        }

    return {"by_category": by_category, "not_covered_scores": score_sep}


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
        "R@1 | R@5 | R@20 | MRR@10 | Co@1 | Avg ms | Peak RAM (GB) |\n"
        "| :--- | :--- | :--- | :--- | :--- | :--- | ---: | "
        "---: | ---: | ---: | ---: | ---: | ---: | ---: |\n"
    )
    if not md_path.exists():
        md_path.write_text(header, encoding="utf-8")

    o = row["overall"]
    line = (
        f"| `{row['exp_id']}` | `{row['chunker']}` | `{row['embedder']}` | `{row['store']}` | "
        f"`{row['retriever']}` | `{row['reranker']}` | {row['n_chunks']} | "
        f"{o['recall1']:.2f} | {o['recall5']:.2f} | {o['recall20']:.2f} | "
        f"{o['mrr10']:.2f} | {o['co1']:.2f} | {o['avg_ms']:.1f} | {row['peak_ram_gb']:.2f} |\n"
    )
    with md_path.open("a", encoding="utf-8") as f:
        f.write(line)
    return md_path
