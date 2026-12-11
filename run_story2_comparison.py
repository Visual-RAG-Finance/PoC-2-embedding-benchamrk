"""
Story 2 (Pair B) — Reproducible Cross-Story PoC Comparison Runner (450-Page Shared Corpus, Q01-Q24)

Runs 100% locally (no cloud APIs) and persists fully reproducible evidence:
  - Complete ranked results for every question and strategy:
    chunk_id, document, page_id, rank, score (and raw_score for reranker)
  - Full run provenance: git commit, CLI command, package & model versions,
    PDF SHA-256 hashes & page counts, extracted JSON hashes, question-file hash,
    and explicit cache status (corpus-fingerprint validated)
  - Explicitly separated chunk-based metrics AND page-based metrics
    (collapsed via `first_occurrence_max_score`: Hit@1, Hit@5, MRR@5,
    mean target-page Recall@5, complete target-page coverage@5 across Q01-Q20)
  - Separate out-of-scope evaluation on Q21-Q24 with explicit reranker score conversion
  - Explicit cached vs. uncached query-embedding timing labels
  - Preserves original baseline files (results/story2_comparison_results.json &
    results/story2_per_query.csv) untouched by writing to --output-prefix by default.

Usage:
    python run_story2_comparison.py --chunker recursive_500t --store sqlite --device cpu
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import psutil

from pipeline.chunkers import load_or_build_chunks_with_meta
from pipeline.embedders import create_embedder, load_or_build_embeddings
from pipeline.evaluator import (
    PAGE_COLLAPSE_RULE,
    PeakMemoryMonitor,
    get_query_text,
    grade_query,
    summarize_experiment,
)
from pipeline.provenance import collect_run_provenance, compute_corpus_fingerprint
from pipeline.rerankers import create_reranker
from pipeline.retrievers import RetrieverRunner
from pipeline.stores import create_store

PROJECT_DIR = Path(__file__).resolve().parent
PDF_DIR = PROJECT_DIR / "data" / "raw_pdfs"
EXTRACTED_DIR = PROJECT_DIR / "data" / "extracted"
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


def write_complete_rankings_csv(path: Path, all_records: dict[str, list[dict]]) -> None:
    """Write every ranked hit for every strategy and question to a flat CSV."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "strategy",
            "query_id",
            "category",
            "is_answerable",
            "rank",
            "chunk_id",
            "document",
            "page_id",
            "score",
            "raw_score",
        ])
        for strategy, recs in all_records.items():
            for rec in recs:
                for hit in rec["ranked_results"]:
                    writer.writerow([
                        strategy,
                        rec["id"],
                        rec["category"],
                        rec["is_answerable"],
                        hit["rank"],
                        hit["chunk_id"],
                        hit["document"],
                        hit["page_id"],
                        hit["score"],
                        hit.get("raw_score", ""),
                    ])


def main():
    parser = argparse.ArgumentParser(description="Run Reproducible Story 2 Comparison (450p, Q01-Q24)")
    parser.add_argument("--chunker", default="recursive_500t")
    parser.add_argument("--embedder", default="ollama_bge_m3")
    parser.add_argument("--store", choices=["numpy", "sqlite", "pgvector"], default="sqlite")
    parser.add_argument("--reranker", default="bge_reranker_512")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--force-rebuild", action="store_true", help="Ignore chunk/embedding caches")
    parser.add_argument(
        "--output-prefix",
        default="story2_reproducible",
        help="Output filename prefix under results/ (default preserves legacy baseline files)",
    )
    args = parser.parse_args()

    queries = json.loads(QUERIES_FILE.read_text(encoding="utf-8"))
    print(f"Loaded {len(queries)} shared questions from {QUERIES_FILE.name}")

    corpus_fp, _ = compute_corpus_fingerprint(EXTRACTED_DIR, PDF_DIR)
    print(f"Corpus fingerprint: {corpus_fp[:12]} (full={corpus_fp})")

    # 1. Chunking & Indexing Profile (corpus-fingerprint-safe caching)
    t_chunk = time.perf_counter()
    chunks, chunk_meta = load_or_build_chunks_with_meta(
        args.chunker,
        force_rebuild=args.force_rebuild,
        extracted_dir=EXTRACTED_DIR,
        pdf_dir=PDF_DIR,
    )
    chunk_time_s = round(time.perf_counter() - t_chunk, 2)
    print(
        f"Chunks ({args.chunker}): {len(chunks)} chunks in {chunk_time_s}s "
        f"(cached={chunk_meta['cached']})"
    )

    with PeakMemoryMonitor() as idx_mon:
        embedder = create_embedder(args.embedder, device=args.device)
        embeddings, embed_meta = load_or_build_embeddings(
            args.chunker,
            embedder,
            chunks,
            force_rebuild=args.force_rebuild,
        )
        store = create_store(args.store)
        store_key = f"story2_{args.chunker}__{args.embedder}__{corpus_fp[:12]}"
        store_meta = store.index(chunks, embeddings, key=store_key)

    index_profile = {
        "chunker": args.chunker,
        "n_chunks": len(chunks),
        "chunk_time_s": chunk_time_s,
        "chunk_meta": chunk_meta,
        "embed_meta": embed_meta,
        "store_meta": store_meta,
        "index_peak_ram_gb": idx_mon.peak_ram_gb,
        "index_peak_vram_gb": idx_mon.peak_vram_gb,
    }
    print(f"Index profile: {index_profile}")

    # 2. Stage-1 Retrieval Comparison (Dense vs. BM25-std vs. BM25-fin vs. Hybrid RRF)
    runner = RetrieverRunner(chunks, store, embedder)
    stage1_strategies = ["dense", "bm25_std", "bm25_fin", "hybrid_rrf"]
    all_summaries: dict[str, dict] = {}
    all_records: dict[str, list[dict]] = {}
    hybrid_candidates: dict[str, tuple[list[tuple[int, float]], float]] = {}
    dense_ms_by_qid: dict[str, float] = {}

    for strat in stage1_strategies:
        recs = []
        for q in queries:
            q_text = get_query_text(q)
            was_query_cached = q_text in runner._query_vec_cache
            t0 = time.perf_counter()
            hits = runner.search(strat, q_text, top_k=args.top_k)
            dt_ms = (time.perf_counter() - t0) * 1000
            if strat == "dense":
                dense_ms_by_qid[q["id"]] = dt_ms
            if strat == "hybrid_rrf":
                hybrid_candidates[q["id"]] = (hits, dt_ms)
            timing_meta = {
                "query_embedding_cached": was_query_cached if strat in ("dense", "hybrid_rrf") else False,
                "timing_scope": (
                    "cached_query_vector_search_only"
                    if (strat == "hybrid_rrf" and was_query_cached)
                    else "uncached_stage1_search"
                ),
            }
            if strat == "hybrid_rrf" and was_query_cached and q["id"] in dense_ms_by_qid:
                timing_meta["estimated_uncached_ms_note"] = (
                    "Reused query vector cached during 'dense' run; add dense query-embed latency for uncached estimate."
                )
            recs.append(grade_query(chunks, q, hits, dt_ms, timing_meta=timing_meta))
        all_records[strat] = recs
        all_summaries[strat] = summarize_experiment(recs)

    # 3. Stage-2 Reranking (explicit single-sigmoid from raw logits)
    print(f"\nRunning Stage-2 Reranker ({args.reranker} on {args.device})...")
    with PeakMemoryMonitor() as rr_mon:
        reranker = create_reranker(args.reranker, device=args.device)
        reranker_meta = reranker.score_conversion_metadata()
        rr_recs = []
        for q in queries:
            q_text = get_query_text(q)
            hits, h_ms = hybrid_candidates[q["id"]]
            t0 = time.perf_counter()
            reranked_with_raw = reranker.rerank_with_raw(q_text, hits, chunks)
            rr_ms = (time.perf_counter() - t0) * 1000
            timing_meta = {
                "stage1_hybrid_cached_ms": round(h_ms, 2),
                "rerank_only_ms": round(rr_ms, 2),
                "query_embedding_cached": True,
                "timing_scope": "cached_stage1_hybrid_plus_rerank",
            }
            rec = grade_query(chunks, q, reranked_with_raw, h_ms + rr_ms, timing_meta=timing_meta)
            rec["rerank_only_ms"] = round(rr_ms, 2)
            rr_recs.append(rec)

    all_records["hybrid_reranked"] = rr_recs
    all_summaries["hybrid_reranked"] = summarize_experiment(rr_recs)
    threshold_sweep = calibrate_thresholds(rr_recs)

    # 4. Print Clean Summary Tables (Chunk-Based & Page-Based clearly separated)
    print("\n=== STORY 2 CHUNK-BASED METRICS (Answerable Q01-Q20) ===")
    print(f"{'Strategy':<18} | {'Hit@1':>6} | {'Hit@5':>6} | {'Hit@20':>6} | {'MRR@5':>6} | {'MRR@10':>6} | {'Avg ms':>8}")
    print("-" * 76)
    for name in stage1_strategies + ["hybrid_reranked"]:
        o = all_summaries[name]["by_category"]["OVERALL"]
        print(
            f"{name:<18} | {o['chunk_hit1']*100:>5.1f}% | {o['chunk_hit5']*100:>5.1f}% | "
            f"{o['chunk_hit20']*100:>5.1f}% | {o['chunk_mrr5']:>6.3f} | {o['chunk_mrr10']:>6.3f} | {o['avg_ms']:>8.1f}"
        )

    print(f"\n=== STORY 2 PAGE-BASED METRICS (Collapsed: {PAGE_COLLAPSE_RULE}, Answerable Q01-Q20) ===")
    print(f"{'Strategy':<18} | {'Hit@1':>6} | {'Hit@5':>6} | {'MRR@5':>6} | {'MeanR@5':>7} | {'Cov@5':>6}")
    print("-" * 66)
    for name in stage1_strategies + ["hybrid_reranked"]:
        o = all_summaries[name]["by_category"]["OVERALL"]
        print(
            f"{name:<18} | {o['page_hit1']*100:>5.1f}% | {o['page_hit5']*100:>5.1f}% | "
            f"{o['page_mrr5']:>6.3f} | {o['page_mean_recall5']*100:>6.1f}% | {o['page_complete_coverage5']*100:>5.1f}%"
        )

    print(
        f"\n=== OUT-OF-SCOPE THRESHOLD SWEEP (Q21-Q24 Separate | score_mode={reranker_meta['score_mode']}) ==="
    )
    for row in threshold_sweep:
        print(
            f"  MIN_RELEVANCE_SCORE={row['threshold']:.2f} | "
            f"OOS Refusal={row['oos_refusal_count']} ({row['oos_refusal_rate']*100:.1f}%) | "
            f"Ans False Refusal={row['ans_false_refusal_count']} ({row['ans_false_refusal_rate']*100:.1f}%)"
        )

    # 5. Assemble Full Provenance & Save Verifiable Outputs (Non-destructive to original baseline)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    hw = {
        "cpu": platform.processor() or platform.machine(),
        "logical_cores": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 1),
        "device": args.device,
    }
    provenance = collect_run_provenance(
        repo_dir=PROJECT_DIR,
        extracted_dir=EXTRACTED_DIR,
        pdf_dir=PDF_DIR,
        queries_file=QUERIES_FILE,
        models={
            "embedder": {
                "name": embedder.name,
                "model_id": getattr(embedder, "model_id", embedder.name),
                "dim": embedder.dim,
            },
            "reranker": reranker_meta,
        },
        cache_status={
            "force_rebuild": args.force_rebuild,
            "chunks_cached": chunk_meta["cached"],
            "chunks_cache_path": chunk_meta["source"],
            "embeddings_cached": embed_meta["cached"],
            "embeddings_cache_path": embed_meta["source"],
            "store_rebuilt": True,
            "hybrid_query_embedding_cached": True,
        },
    )

    json_path = RESULTS_DIR / f"{args.output_prefix}_results.json"
    json_path.write_text(
        json.dumps(
            {
                "provenance": provenance,
                "hardware": hw,
                "config": vars(args),
                "page_collapse_rule": PAGE_COLLAPSE_RULE,
                "reranker_score_conversion": reranker_meta,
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

    csv_path = RESULTS_DIR / f"{args.output_prefix}_per_query.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "id", "category", "is_answerable", "expected_page_ids",
            "dense_chunk_rank", "dense_page_rank",
            "bm25_std_chunk_rank", "bm25_std_page_rank",
            "bm25_fin_chunk_rank", "bm25_fin_page_rank",
            "hybrid_chunk_rank", "hybrid_page_rank",
            "reranked_chunk_rank", "reranked_page_rank",
            "reranked_top1_page", "reranked_score", "reranked_raw_score",
            "reranked_total_ms",
        ])
        for i, q in enumerate(queries):
            r_rr = all_records["hybrid_reranked"][i]
            writer.writerow([
                q["id"],
                q["category"],
                r_rr["is_answerable"],
                ";".join(r_rr["expected_page_ids"]),
                all_records["dense"][i]["chunk_first_rank"],
                all_records["dense"][i]["page_first_rank"],
                all_records["bm25_std"][i]["chunk_first_rank"],
                all_records["bm25_std"][i]["page_first_rank"],
                all_records["bm25_fin"][i]["chunk_first_rank"],
                all_records["bm25_fin"][i]["page_first_rank"],
                all_records["hybrid_rrf"][i]["chunk_first_rank"],
                all_records["hybrid_rrf"][i]["page_first_rank"],
                r_rr["chunk_first_rank"],
                r_rr["page_first_rank"],
                r_rr["top1_page_id"],
                r_rr["top1_score"],
                r_rr["top1_raw_score"],
                r_rr["latency_ms"],
            ])

    rankings_csv_path = RESULTS_DIR / f"{args.output_prefix}_rankings.csv"
    write_complete_rankings_csv(rankings_csv_path, all_records)

    print(
        f"\nSaved reproducible outputs:\n"
        f"  - {json_path}\n"
        f"  - {csv_path}\n"
        f"  - {rankings_csv_path}"
    )


if __name__ == "__main__":
    main()
