"""Hungarian feasibility comparison: Ranking API vs Gemini LLM rerankers.

Runs each ranker over the translated scidocs-hu40 pools (plus the English
scidocs-en40 subset as a reference baseline) and writes metrics/latency CSVs.

Usage:
    env -u GOOGLE_APPLICATION_CREDENTIALS .venv/bin/python -m scripts.eval_hu
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from src import data, metrics
from src.evaluate import _percentile

DATASETS = ["scidocs-hu40", "scidocs-en40"]
RANKING_API_MODELS = ["semantic-ranker-default@latest"]
GEMINI_MODELS = ["gemini-3.6-flash", "gemini-3.5-flash-lite"]
GEMINI_WORKERS = 4


def run_ranker(ranker, model: str, dataset: str, pools, qrels, output_dir: str,
               workers: int = 1):
    def one(pool):
        return pool.query_id, ranker.rank(pool.query, pool.records, model)

    results = []
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool_exec:
            for i, res in enumerate(pool_exec.map(one, pools), start=1):
                results.append(res)
                if i % 10 == 0 or i == len(pools):
                    print(f"    [{model} / {dataset}] {i}/{len(pools)}", flush=True)
    else:
        for i, pool in enumerate(pools, start=1):
            results.append(one(pool))
            if i % 10 == 0 or i == len(pools):
                print(f"    [{model} / {dataset}] {i}/{len(pools)}", flush=True)

    run = {qid: out.scores for qid, out in results}
    latencies = [out.latency_s for _, out in results]

    raw_dir = os.path.join(output_dir, "raw", dataset)
    os.makedirs(raw_dir, exist_ok=True)
    with open(os.path.join(raw_dir, f"{model.replace('/', '_')}.json"), "w") as f:
        json.dump(run, f)

    metric_row = {"model": model, "dataset": dataset,
                  **metrics.compute_metrics(run, qrels)}
    latency_row = {
        "model": model,
        "dataset": dataset,
        "queries": len(pools),
        "latency_p50_ms": round(_percentile(latencies, 50) * 1000, 1),
        "latency_p95_ms": round(_percentile(latencies, 95) * 1000, 1),
        "latency_mean_ms": round(statistics.mean(latencies) * 1000, 1),
    }
    return metric_row, latency_row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--limit", type=int, default=None,
                        help="cap the number of queries (smoke test)")
    parser.add_argument("--output", default="results/hu")
    args = parser.parse_args()

    from src.gemini_ranker import GeminiRanker
    from src.ranker import Ranker

    rank_api = Ranker()
    gemini = GeminiRanker()

    os.makedirs(args.output, exist_ok=True)
    metric_rows, latency_rows = [], []

    for dataset in args.datasets:
        corpus, queries, qrels = data.load_dataset(dataset)
        pools = data.build_candidate_pools(corpus, queries, qrels)
        pools.sort(key=lambda p: p.query_id)
        if args.limit:
            pools = pools[: args.limit]
        print(f"\n=== {dataset}: {len(pools)} queries ===", flush=True)

        for model in RANKING_API_MODELS:
            metric_row, latency_row = run_ranker(
                rank_api, model, dataset, pools, qrels, args.output
            )
            metric_rows.append(metric_row)
            latency_rows.append(latency_row)
        for model in GEMINI_MODELS:
            metric_row, latency_row = run_ranker(
                gemini, model, dataset, pools, qrels, args.output,
                workers=GEMINI_WORKERS,
            )
            metric_rows.append(metric_row)
            latency_rows.append(latency_row)

    metrics_df = pd.DataFrame(metric_rows)
    latency_df = pd.DataFrame(latency_rows)
    metrics_df.to_csv(os.path.join(args.output, "metrics.csv"), index=False)
    latency_df.to_csv(os.path.join(args.output, "latency.csv"), index=False)
    print("\n=== Metrics ===")
    print(metrics_df.to_string(index=False))
    print("\n=== Latency ===")
    print(latency_df.to_string(index=False))


if __name__ == "__main__":
    main()
