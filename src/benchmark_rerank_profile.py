"""
Stage-2 Reranker Benchmark & Index-Time / Query-Time RAM & VRAM Profiler

Directly supports the Scrum ticket:
  "Measure Dense vs BM25 vs Hybrid+Reranked Recall@5, MRR, query latency,
   and peak RAM/VRAM (separating index-time embedding from query-time
   reranking on CPU vs GPU); publish retrieval-findings.md"

Run each task in a SEPARATE process so RAM/VRAM measurements stay isolated:

  1. Query-time Hybrid + Reranked benchmark + RAM/VRAM profile:
     python src/benchmark_rerank_profile.py --task rerank --device cpu --tokenizer standard
     python src/benchmark_rerank_profile.py --task rerank --device cpu --tokenizer financial

  2. Index-time embedding RAM/VRAM profile (sample of 50 chunks on CPU, 100 on GPU):
     python src/benchmark_rerank_profile.py --task profile-embed --device cpu --sample-size 50

  3. On an NVIDIA GPU machine (teammate laptop or Colab T4):
     python src/benchmark_rerank_profile.py --task rerank --device cuda --tokenizer standard
     python src/benchmark_rerank_profile.py --task profile-embed --device cuda --sample-size 100
"""

import argparse
import gc
import json
import os
import platform
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

# Reuse retrieval & grading helpers from benchmark.py (no duplication)
from benchmark import (
    BM25Index,
    CHUNKS_FILE,
    EMBEDDINGS_FILE,
    QUERIES_FILE,
    RESULTS_DIR,
    RRF_K,
    TOKENIZERS,
    TOP_K,
    grade_results,
    l2_normalize,
    print_failures,
    print_summary_table,
    rrf_merge,
    search_bge_m3,
    summarize_records,
)

EMBED_MODEL_ID = "BAAI/bge-m3"
RERANK_MODEL_ID = "BAAI/bge-reranker-v2-m3"


# ==========================================
# MEMORY PROFILING HELPERS
# ==========================================

class PeakMemoryMonitor:
    """Polls process RSS RAM (GB) in a background thread to capture true peak RAM."""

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
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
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
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        return 0.0


def get_hardware_info(device: str) -> dict:
    info = {
        "device": device,
        "cpu": platform.processor() or platform.machine(),
        "cpu_cores_logical": os.cpu_count(),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 1),
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_total_vram_gb": (
            round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1)
            if torch.cuda.is_available()
            else 0.0
        ),
    }
    return info


# ==========================================
# TASK 1: HYBRID + RERANKED (QUERY-TIME)
# ==========================================

def run_rerank_benchmark(device: str, tokenizer_name: str, batch_size: int):
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    queries = json.loads(QUERIES_FILE.read_text(encoding="utf-8"))
    doc_embeddings = l2_normalize(np.load(EMBEDDINGS_FILE).astype(np.float32))

    print(f"Building BM25 ({tokenizer_name}) and Hybrid RRF Top-{TOP_K} candidates...")
    bm25_index = BM25Index(
        [c["content"] for c in chunks],
        tokenizer=TOKENIZERS[tokenizer_name],
    )

    hybrid_candidates: dict[str, tuple[list[tuple[int, float]], float]] = {}
    for q in queries:
        t0 = time.perf_counter()
        dense_hits = search_bge_m3(q["query"], doc_embeddings, top_k=TOP_K)
        kw_hits = bm25_index.search(q["query"], top_k=TOP_K)
        fused = rrf_merge(dense_hits, kw_hits, top_k=TOP_K, k=RRF_K)
        hybrid_ms = (time.perf_counter() - t0) * 1000
        hybrid_candidates[q["id"]] = (fused, hybrid_ms)

    # Free doc_embeddings before loading CrossEncoder to keep RAM measurement clean
    del doc_embeddings
    gc.collect()

    print(f"\nLoading {RERANK_MODEL_ID} on device='{device}'...")
    model_kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}

    with PeakMemoryMonitor() as monitor:
        t_load = time.perf_counter()
        reranker = CrossEncoder(
            RERANK_MODEL_ID,
            device=device,
            automodel_args=model_kwargs,
        )
        load_s = time.perf_counter() - t_load
        print(f"Loaded in {load_s:.2f} s. Reranking {len(queries)} queries x Top-{TOP_K}...")

        reranked_records = []
        rerank_only_latencies = []

        for q in queries:
            fused_hits, hybrid_ms = hybrid_candidates[q["id"]]
            pairs = [(q["query"], chunks[idx]["content"]) for idx, _ in fused_hits]

            t0 = time.perf_counter()
            scores = reranker.predict(pairs, batch_size=batch_size, show_progress_bar=False)
            rerank_ms = (time.perf_counter() - t0) * 1000
            rerank_only_latencies.append(rerank_ms)

            reranked_hits = sorted(
                [(fused_hits[i][0], float(scores[i])) for i in range(len(fused_hits))],
                key=lambda x: x[1],
                reverse=True,
            )

            rec = grade_results(chunks, q, reranked_hits, rerank_ms)
            rec["hybrid_stage1_ms"] = round(hybrid_ms, 2)
            rec["end_to_end_ms"] = round(hybrid_ms + rerank_ms, 2)
            rec["top1_rerank_score"] = round(reranked_hits[0][1], 4) if reranked_hits else None
            reranked_records.append(rec)

    summary = summarize_records(reranked_records)
    label = f"Hybrid ({tokenizer_name}) + Reranked ({RERANK_MODEL_ID}, {device})"
    print_summary_table(label, summary)
    print_failures(label, reranked_records)

    memory_stats = {
        "stage": "query_time_reranking",
        "model": RERANK_MODEL_ID,
        "device": device,
        "precision": "fp16" if device == "cuda" else "fp32",
        "batch_size": batch_size,
        "model_load_s": round(load_s, 2),
        "peak_ram_gb": monitor.peak_ram_gb,
        "peak_vram_gb": monitor.peak_vram_gb,
        "avg_rerank_only_ms": round(float(np.mean(rerank_only_latencies)), 1),
        "p95_rerank_only_ms": round(float(np.percentile(rerank_only_latencies, 95)), 1),
    }

    print("\n=== QUERY-TIME RERANKING MEMORY & LATENCY PROFILE ===")
    for k, v in memory_stats.items():
        print(f"  {k:<22}: {v}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"rerank_{tokenizer_name}_{device}.json"
    out_path.write_text(
        json.dumps(
            {
                "hardware": get_hardware_info(device),
                "memory_profile": memory_stats,
                "summary": summary,
                "records": reranked_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved reranker results to: {out_path}")


# ==========================================
# TASK 2: INDEX-TIME EMBEDDING PROFILE
# ==========================================

def run_embed_profile(device: str, sample_size: int, batch_size: int):
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    sample_texts = [c["content"] for c in chunks[:sample_size]]
    total_chunks = len(chunks)

    print(
        f"\nProfiling index-time embedding with {EMBED_MODEL_ID} "
        f"on device='{device}' ({sample_size} chunks, batch_size={batch_size})..."
    )
    model_kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}

    with PeakMemoryMonitor() as monitor:
        t_load = time.perf_counter()
        embedder = SentenceTransformer(
            EMBED_MODEL_ID,
            device=device,
            model_kwargs=model_kwargs,
        )
        load_s = time.perf_counter() - t_load

        t_enc = time.perf_counter()
        embs = embedder.encode(
            sample_texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
        )
        encode_s = time.perf_counter() - t_enc

    chunks_per_sec = sample_size / max(encode_s, 1e-6)
    est_full_corpus_min = (total_chunks / chunks_per_sec) / 60.0

    profile = {
        "stage": "index_time_embedding",
        "model": EMBED_MODEL_ID,
        "device": device,
        "precision": "fp16" if device == "cuda" else "fp32",
        "sample_chunks": sample_size,
        "batch_size": batch_size,
        "embedding_dim": int(embs.shape[1]),
        "model_load_s": round(load_s, 2),
        "encode_time_s": round(encode_s, 2),
        "chunks_per_sec": round(chunks_per_sec, 2),
        "est_time_3960_chunks_min": round(est_full_corpus_min, 2),
        "peak_ram_gb": monitor.peak_ram_gb,
        "peak_vram_gb": monitor.peak_vram_gb,
    }

    print("\n=== INDEX-TIME EMBEDDING MEMORY & SPEED PROFILE ===")
    for k, v in profile.items():
        print(f"  {k:<26}: {v}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"profile_embed_{device}.json"
    out_path.write_text(
        json.dumps(
            {
                "hardware": get_hardware_info(device),
                "memory_profile": profile,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved embedding profile to: {out_path}")


# ==========================================
# ENTRY POINT
# ==========================================

def main():
    parser = argparse.ArgumentParser(
        description="Stage-2 Reranker benchmark & Index-time / Query-time RAM/VRAM profiler."
    )
    parser.add_argument(
        "--task",
        choices=["rerank", "profile-embed"],
        required=True,
        help="Run 'rerank' (query-time) or 'profile-embed' (index-time) in separate processes.",
    )
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Device to run on ('cpu' or 'cuda').",
    )
    parser.add_argument(
        "--tokenizer",
        choices=list(TOKENIZERS.keys()),
        default="standard",
        help="BM25 tokenizer for Hybrid stage-1 candidates (used with --task rerank).",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=50,
        help="Number of chunks to embed during --task profile-embed (default: 50).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for embedding/reranking (default: 8).",
    )
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "Requested --device cuda, but torch.cuda.is_available() is False on this machine."
        )

    if args.task == "rerank":
        run_rerank_benchmark(args.device, args.tokenizer, args.batch_size)
    else:
        run_embed_profile(args.device, args.sample_size, args.batch_size)


if __name__ == "__main__":
    main()
