"""
Story 2 (Pair B) — Full Cross-Story PoC Comparison Runner (450-Page Shared Corpus, Q01-Q24)

Runs 100% locally (no cloud APIs) and logs every verifiable metric required for
CAPSTONE_CROSS_STORY_COMPARISON.md:
  - Total chunking/indexing time, index disk footprint (MB), Peak RAM/VRAM, hardware specs
  - Dense (BGE-M3) vs. BM25 (standard & financial) vs. Hybrid RRF vs. Hybrid + Reranked
  - Hit@1, Hit@5 / Recall@5, MRR overall and across all 5 answerable categories
  - Out-of-scope refusal rate on Q21-Q24 using normalized sigmoid reranker scores
    across candidate MIN_RELEVANCE_SCORE thresholds
  - Saves verifiable JSON + CSV outputs in results/

Usage:
    python src/ingestion.py
    python run_story2_comparison.py --chunker recursive_500t --store sqlite --device cpu
"""

import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import psutil

from pipeline.chunkers import load_or_build_chunks
from pipeline.embedders import create_embedder, load_or_build_embeddings
from pipeline.evaluator import PeakMemoryMonitor, get_query_text, grade_query, summarize_experiment
from pipeline.rerankers import create_reranker
from pipeline.retrievers import RetrieverRunner
from pipeline.stores import create_store

PROJECT_DIR = Path(__file__).resolve().parent
QUERIES_FILE = PROJECT_DIR / "data" / "test_queries.json"
RESULTS_DIR = PROJECT_DIR / "results"


def calibrate_thresholds(records: list[dict], thresholds=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7)):
    """Evaluate out-of-scope refusal (Q21-Q24) vs. false refusal on answerable (Q01-Q20)."""
    ans = [r for r in records if r["is_answerable"]]
    oos = [r for r in records if not r["is_answerable"]]
    sweep = []
    for t in thresholds:
        oos_refused = sum(1 for r in oos if (r["top1_score"] or 0.0) < t)
        ans_false_refused = sum(1 for r in ans if (r["top1_score"] or 0.0) < t)
        sweep.append({
            "threshold": t,
            "oos_refusal_count": f"{oos_refused}/{len(oos)}",
            "oos_refusal_rate": round(oos_refused / max(len(oos), 1), 4),
            "ans_false_refusal_count": f"{ans_false_refused}/{len(ans)}",
            "ans_false_refusal_rate": round(ans_false_refused / max(len(ans), 1), 4),
        })
    return sweep


def main():
    parser = argparse.ArgumentParser(description="Run Story 2 Cross-Story Comparison (450p, Q01-Q24)")
    parser.add_argument("--chunker", default="recursive_500t")
    parser.add_argument("--embedder", default="ollama_bge_m3")
    parser.add_argument("--store", choices=["numpy", "sqlite", "pgvector"], default="sqlite")
    parser.add_argument("--reranker", default="bge_reranker_512")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()

    queries = json.loads(QUERIES_FILE.read_text(encoding="utf-8"))
    print(f"Loaded {len(queries)} shared questions from {QUERIES_FILE.name}")

    # 1. Chunking & Indexing Profile
    t_chunk = time.perf_counter()
    chunks = load_or_build_chunks(args.chunker)
    chunk_time_s = round(time.perf_counter() - t_chunk, 2)
    print(f"Chunks ({args.chunker}): {len(chunks)} chunks in {chunk_time_s}s")

    with PeakMemoryMonitor() as idx_mon:
        embedder = create_embedder(args.embedder, device=args.device)
        embeddings, embed_meta = load_or_build_embeddings(args.chunker, embedder, chunks)
        store = create_store(args.store)
        store_meta = store.index(chunks, embeddings, key=f"story2_{args.chunker}__{args.embedder}")

    index_profile = {
        "chunker": args.chunker,
        "n_chunks": len(chunks),
        "chunk_time_s": chunk_time_s,
        "embed_meta": embed_meta,
        "store_meta": store_meta,
        "index_peak_ram_gb": idx_mon.peak_ram_gb,
        "index_peak_vram_gb": idx_mon.peak_vram_gb,
    }
    print(f"Index profile: {index_profile}")

    # 2. Stage-1 Retrieval Comparison (Dense vs. BM25-std vs. BM25-fin vs. Hybrid RRF)
    runner = RetrieverRunner(chunks, store, embedder)
    stage1_strategies = ["dense", "bm25_std", "bm25_fin", "hybrid_rrf"]
    all_summaries = {}
    all_records = {}
    hybrid_candidates = {}

    for strat in stage1_strategies:
        recs = []
        for q in queries:
            q_text = get_query_text(q)
            t0 = time.perf_counter()
            hits = runner.search(strat, q_text, top_k=args.top_k)
            dt_ms = (time.perf_counter() - t0) * 1000
            if strat == "hybrid_rrf":
                hybrid_candidates[q["id"]] = (hits, dt_ms)
            recs.append(grade_query(chunks, q, hits, dt_ms))
        all_records[strat] = recs
        all_summaries[strat] = summarize_experiment(recs)

    # 3. Stage-2 Reranking (Hybrid + bge-reranker-v2-m3 with normalized sigmoid scores)
    print(f"\nRunning Stage-2 Reranker ({args.reranker} on {args.device})...")
    with PeakMemoryMonitor() as rr_mon:
        reranker = create_reranker(args.reranker, device=args.device)
        rr_recs = []
        for q in queries:
            q_text = get_query_text(q)
            hits, h_ms = hybrid_candidates[q["id"]]
            t0 = time.perf_counter()
            reranked = reranker.rerank(q_text, hits, chunks)
            rr_ms = (time.perf_counter() - t0) * 1000
            rec = grade_query(chunks, q, reranked, h_ms + rr_ms)
            rec["rerank_only_ms"] = round(rr_ms, 2)
            rr_recs.append(rec)

    all_records["hybrid_reranked"] = rr_recs
    all_summaries["hybrid_reranked"] = summarize_experiment(rr_recs)
    threshold_sweep = calibrate_thresholds(rr_recs)

    # 4. Print Clean Summary Tables
    print("\n=== STORY 2 OVERALL COMPARISON (20 Answerable Questions: Q01-Q20) ===")
    print(f"{'Strategy':<18} | {'Hit@1':>6} | {'Hit@5':>6} | {'Hit@20':>6} | {'MRR@10':>6} | {'Co@1':>6} | {'Avg ms':>8}")
    print("-" * 76)
    for name in stage1_strategies + ["hybrid_reranked"]:
        o = all_summaries[name]["by_category"]["OVERALL"]
        print(
            f"{name:<18} | {o['recall1']*100:>5.1f}% | {o['recall5']*100:>5.1f}% | "
            f"{o['recall20']*100:>5.1f}% | {o['mrr10']:>6.3f} | {o['co1']*100:>5.1f}% | {o['avg_ms']:>8.1f}"
        )

    print("\n=== HYBRID + RERANKED PER-CATEGORY BREAKDOWN ===")
    for cat, s in all_summaries["hybrid_reranked"]["by_category"].items():
        print(
            f"  {cat:<15} (N={s['n']:>2}): Hit@1={s['recall1']*100:5.1f}% | "
            f"Hit@5={s['recall5']*100:5.1f}% | MRR={s['mrr10']:.3f} | Avg={s['avg_ms']:.1f}ms"
        )

    print("\n=== OUT-OF-SCOPE THRESHOLD SWEEP (Normalized Sigmoid Reranker Score, Q21-Q24) ===")
    for row in threshold_sweep:
        print(
            f"  MIN_RELEVANCE_SCORE={row['threshold']:.2f} | "
            f"OOS Refusal={row['oos_refusal_count']} ({row['oos_refusal_rate']*100:.1f}%) | "
            f"Ans False Refusal={row['ans_false_refusal_count']} ({row['ans_false_refusal_rate']*100:.1f}%)"
        )

    # 5. Save Verifiable JSON + CSV Outputs
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    hw = {
        "cpu": platform.processor() or platform.machine(),
        "logical_cores": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 1),
        "device": args.device,
    }
    json_path = RESULTS_DIR / "story2_comparison_results.json"
    json_path.write_text(
        json.dumps(
            {
                "hardware": hw,
                "config": vars(args),
                "index_profile": index_profile,
                "rerank_memory": {
                    "peak_ram_gb": rr_mon.peak_ram_gb,
                    "peak_vram_gb": rr_mon.peak_vram_gb,
                },
                "summaries": all_summaries,
                "threshold_sweep": threshold_sweep,
                "records": all_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    csv_path = RESULTS_DIR / "story2_per_query.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id", "category", "is_answerable", "expected_page_ids",
            "dense_rank", "bm25_std_rank", "bm25_fin_rank", "hybrid_rank",
            "reranked_rank", "reranked_top1_page", "reranked_sigmoid_score", "reranked_total_ms",
        ])
        for i, q in enumerate(queries):
            r_rr = all_records["hybrid_reranked"][i]
            writer.writerow([
                q["id"],
                q["category"],
                r_rr["is_answerable"],
                ";".join(r_rr["expected_page_ids"]),
                all_records["dense"][i]["first_rank"],
                all_records["bm25_std"][i]["first_rank"],
                all_records["bm25_fin"][i]["first_rank"],
                all_records["hybrid_rrf"][i]["first_rank"],
                r_rr["first_rank"],
                r_rr["top1_page_id"],
                r_rr["top1_score"],
                r_rr["latency_ms"],
            ])

    print(f"\nSaved verifiable outputs:\n  - {json_path}\n  - {csv_path}")


if __name__ == "__main__":
    main()
