"""
Unified Modular RAG Experiment Runner

Supports running any single combination OR preset controlled ablation suites
across Chunkers, Embedders, Stores (numpy / sqlite / pgvector), Search Strategies,
Rerankers, and optional Stage-6 Ollama qwen3:8b generation.

Examples:
    # Single experiment
    python run_experiment.py --chunker recursive_500t --embedder ollama_bge_m3 --store numpy --retriever hybrid_rrf --reranker bge_reranker_512

    # Controlled ablation suites (change 1 variable at a time)
    python run_experiment.py --suite chunkers
    python run_experiment.py --suite embedders
    python run_experiment.py --suite retrievers
    python run_experiment.py --suite rerankers
    python run_experiment.py --suite stores
"""

import argparse
import json
import time
from pathlib import Path

from pipeline.chunkers import CHUNKER_REGISTRY, load_or_build_chunks
from pipeline.embedders import EMBEDDER_CHOICES, create_embedder, load_or_build_embeddings
from pipeline.evaluator import (
    PeakMemoryMonitor,
    append_leaderboard_markdown,
    generate_answer_ollama,
    get_query_text,
    grade_query,
    summarize_experiment,
)
from pipeline.rerankers import RERANKER_CHOICES, create_reranker
from pipeline.retrievers import RETRIEVER_CHOICES, RetrieverRunner
from pipeline.stores import DEFAULT_PG_URL, STORE_CHOICES, create_store

PROJECT_DIR = Path(__file__).resolve().parent
QUERIES_FILE = PROJECT_DIR / "data" / "test_queries.json"
RESULTS_DIR = PROJECT_DIR / "results"


def print_table(title: str, by_category: dict):
    print(f"\n=== {title} ===")
    hdr = (
        f"{'Category':<15} | {'N':>2} | {'R@1':>5} | {'R@5':>5} | {'R@20':>5} | "
        f"{'MRR@10':>6} | {'Co@1':>5} | {'Zero%':>5} | {'Avg ms':>7} | {'P95 ms':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for cat, s in by_category.items():
        print(
            f"{cat:<15} | {s['n']:>2} | {s['recall1']:>5.2f} | {s['recall5']:>5.2f} | "
            f"{s['recall20']:>5.2f} | {s['mrr10']:>6.2f} | {s['co1']:>5.2f} | "
            f"{s['zero_pct']:>4.1f}% | {s['avg_ms']:>7.1f} | {s['p95_ms']:>7.1f}"
        )


def run_single(
    chunker: str,
    embedder_name: str,
    store_name: str,
    retriever_name: str,
    reranker_name: str,
    device: str = "cpu",
    top_k: int = 20,
    database_url: str = DEFAULT_PG_URL,
    force_rebuild: bool = False,
    generate_model: str | None = None,
    generate_limit: int = 5,
) -> dict:
    queries = json.loads(QUERIES_FILE.read_text(encoding="utf-8"))
    exp_id = f"{chunker}__{embedder_name}__{store_name}__{retriever_name}__{reranker_name}"

    print(f"\n>>> Running Experiment: {exp_id} (device={device})")
    chunks = load_or_build_chunks(chunker, force_rebuild=force_rebuild)
    print(f"    Chunks: {len(chunks)} (max chars={max(c['char_count'] for c in chunks)})")

    with PeakMemoryMonitor() as monitor:
        embedder = create_embedder(embedder_name, device=device)
        embeddings, embed_meta = load_or_build_embeddings(
            chunker, embedder, chunks, force_rebuild=force_rebuild
        )
        print(f"    Embeddings: {embeddings.shape} (cached={embed_meta['cached']})")

        store = create_store(store_name, database_url=database_url)
        store_meta = store.index(chunks, embeddings, key=f"{chunker}__{embedder_name}")
        print(f"    Store indexed: {store_meta}")

        runner = RetrieverRunner(chunks, store, embedder)
        reranker = create_reranker(reranker_name, device=device)

        records = []
        gen_samples = []
        for q in queries:
            q_text = get_query_text(q)
            t0 = time.perf_counter()
            stage1 = runner.search(retriever_name, q_text, top_k=top_k)
            final_hits = reranker.rerank(q_text, stage1, chunks)
            dt_ms = (time.perf_counter() - t0) * 1000
            rec = grade_query(chunks, q, final_hits, dt_ms)
            records.append(rec)

            if generate_model and len(gen_samples) < generate_limit and final_hits:
                top5_chunks = [chunks[idx] for idx, _ in final_hits[:5]]
                ans, gen_ms = generate_answer_ollama(q_text, top5_chunks, model=generate_model)
                gen_samples.append({
                    "id": q["id"],
                    "query": q_text,
                    "expected_answer": q.get("expected_answer"),
                    "answer": ans,
                    "gen_ms": gen_ms,
                    "top5_pages": [(c["company"], c["page"]) for c in top5_chunks],
                })

    summary = summarize_experiment(records)
    print_table(exp_id, summary["by_category"])

    if summary["not_covered_scores"]:
        nc = summary["not_covered_scores"]
        print(
            f"    NOT_COVERED Score Separation (n={nc['n_unanswerable']}): "
            f"Answerable Top-1 [min={nc['answerable_top1_min']}, med={nc['answerable_top1_median']}] vs. "
            f"Out-of-Scope Top-1 [max={nc['unanswerable_top1_max']}, med={nc['unanswerable_top1_median']}]"
        )

    misses = [r for r in records if r["is_answerable"] and r["recall5"] == 0.0]
    if misses:
        print(f"    Top-5 Misses ({len(misses)}):")
        for m in misses[:10]:
            print(
                f"      - {m['id']} ({m['category']}): rank={m['first_rank']} | "
                f"expected={m['expected_page_ids']} | got_top1={m['top1_page_id']}"
            )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    result_payload = {
        "exp_id": exp_id,
        "config": {
            "chunker": chunker,
            "embedder": embedder_name,
            "store": store_name,
            "retriever": retriever_name,
            "reranker": reranker_name,
            "device": device,
            "top_k": top_k,
        },
        "corpus": {
            "n_chunks": len(chunks),
            "max_char_count": max(c["char_count"] for c in chunks),
        },
        "embed_meta": embed_meta,
        "store_meta": store_meta,
        "memory": {
            "peak_ram_gb": monitor.peak_ram_gb,
            "peak_vram_gb": monitor.peak_vram_gb,
        },
        "summary": summary,
        "records": records,
        "generation_samples": gen_samples,
    }
    out_json = RESULTS_DIR / f"exp_{exp_id}.json"
    out_json.write_text(json.dumps(result_payload, indent=2), encoding="utf-8")

    lb_path = append_leaderboard_markdown(
        RESULTS_DIR,
        {
            "exp_id": exp_id,
            "chunker": chunker,
            "embedder": embedder_name,
            "store": store_name,
            "retriever": retriever_name,
            "reranker": reranker_name,
            "n_chunks": len(chunks),
            "overall": summary["by_category"]["OVERALL"],
            "peak_ram_gb": monitor.peak_ram_gb,
        },
    )
    print(f"    Saved JSON: {out_json.name} | Updated leaderboard: {lb_path.name}")
    return result_payload


def main():
    parser = argparse.ArgumentParser(description="Modular RAG Benchmark Runner")
    parser.add_argument("--chunker", choices=list(CHUNKER_REGISTRY), default="recursive_500t")
    parser.add_argument("--embedder", choices=EMBEDDER_CHOICES, default="ollama_bge_m3")
    parser.add_argument("--store", choices=STORE_CHOICES, default="numpy")
    parser.add_argument("--retriever", choices=RETRIEVER_CHOICES, default="hybrid_rrf")
    parser.add_argument("--reranker", choices=RERANKER_CHOICES, default="none")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--database-url", default=DEFAULT_PG_URL)
    parser.add_argument("--force-rebuild", action="store_true")
    parser.add_argument("--generate", default=None, help="Optional Ollama LLM (e.g. qwen3:8b)")
    parser.add_argument("--generate-limit", type=int, default=5)
    parser.add_argument(
        "--suite",
        choices=["chunkers", "embedders", "retrievers", "rerankers", "stores"],
        default=None,
        help="Run a preset controlled 1-variable ablation suite.",
    )
    args = parser.parse_args()

    if args.suite is None:
        run_single(
            args.chunker,
            args.embedder,
            args.store,
            args.retriever,
            args.reranker,
            device=args.device,
            top_k=args.top_k,
            database_url=args.database_url,
            force_rebuild=args.force_rebuild,
            generate_model=args.generate,
            generate_limit=args.generate_limit,
        )
        return

    if args.suite == "chunkers":
        for ch in ["fixed_v1", "recursive_500t", "page_level", "semantic"]:
            run_single(ch, args.embedder, args.store, "hybrid_rrf", "none", device=args.device)
    elif args.suite == "embedders":
        for emb in ["st_minilm", "st_bge_small", "ollama_bge_m3"]:
            run_single(args.chunker, emb, "numpy", "dense", "none", device=args.device)
    elif args.suite == "retrievers":
        for ret in ["dense", "bm25_std", "bm25_fin", "hybrid_rrf"]:
            run_single(args.chunker, args.embedder, args.store, ret, "none", device=args.device)
    elif args.suite == "rerankers":
        for rr in ["none", "minilm_reranker", "bge_reranker_512"]:
            run_single(args.chunker, args.embedder, args.store, "hybrid_rrf", rr, device=args.device)
    elif args.suite == "stores":
        for st in ["numpy", "sqlite", "pgvector"]:
            run_single(args.chunker, args.embedder, st, "hybrid_rrf", "none", device=args.device, database_url=args.database_url)


if __name__ == "__main__":
    main()
