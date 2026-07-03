"""CLI entry point: compare semantic-ranker models on BEIR.

Usage:
    export PROJECT_ID=my-gcp-project
    python -m src.evaluate                     # default small datasets, both models
    python -m src.evaluate --datasets nfcorpus # single dataset smoke test
    python -m src.evaluate --full              # full BEIR set (slow, uses quota)
    python -m src.evaluate --check             # API connectivity check only

Outputs (under --output, default 'results/'):
    metrics.csv          model x dataset -> NDCG@k / Recall@k / MRR@k, + Macro Avg.
    latency.csv          model x dataset -> P50/P95/mean latency, total requests
    raw/<dataset>/<model>.json   raw predicted scores per query
"""

from __future__ import annotations

import argparse
import json
import os
import statistics

import pandas as pd

import config
from src import data, metrics


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    # Nearest-rank method.
    idx = min(len(ordered) - 1, int(round(pct / 100.0 * (len(ordered) - 1))))
    return ordered[idx]


def evaluate_model_on_dataset(
    ranker: Ranker,
    model: str,
    dataset: str,
    pools: list[data.QueryPool],
    qrels: dict,
    output_dir: str,
) -> tuple[dict, dict]:
    """Rerank every query pool with `model`; return (metric_row, latency_row)."""
    run: dict[str, dict[str, float]] = {}
    latencies: list[float] = []
    total_requests = 0

    for i, pool in enumerate(pools, start=1):
        outcome = ranker.rank(pool.query, pool.records, model)
        run[pool.query_id] = outcome.scores
        latencies.append(outcome.latency_s)
        total_requests += outcome.n_requests
        if i % 25 == 0 or i == len(pools):
            print(f"    [{model} / {dataset}] {i}/{len(pools)} queries", flush=True)

    # Persist raw scores for later inspection.
    raw_dir = os.path.join(output_dir, "raw", dataset)
    os.makedirs(raw_dir, exist_ok=True)
    with open(os.path.join(raw_dir, f"{model}.json"), "w") as f:
        json.dump(run, f)

    metric_values = metrics.compute_metrics(run, qrels)
    metric_row = {"model": model, "dataset": dataset, **metric_values}

    latency_row = {
        "model": model,
        "dataset": dataset,
        "queries": len(pools),
        "total_requests": total_requests,
        "latency_p50_ms": round(_percentile(latencies, 50) * 1000, 1),
        "latency_p95_ms": round(_percentile(latencies, 95) * 1000, 1),
        "latency_mean_ms": round(
            (statistics.mean(latencies) if latencies else 0.0) * 1000, 1
        ),
    }
    return metric_row, latency_row


def connectivity_check(ranker: Ranker) -> None:
    """Rank the official three-doc example and print scores as a sanity check."""
    records = [
        data.Record("1", "Gemini", "The Gemini zodiac symbol depicts two figures."),
        data.Record(
            "2", "Gemini", "Gemini is a cutting edge large language model by Google."
        ),
        data.Record(
            "3", "Gemini Constellation", "Gemini is a constellation in the night sky."
        ),
    ]
    for model in config.MODELS:
        outcome = ranker.rank("what is Google gemini?", records, model)
        ranked = sorted(outcome.scores.items(), key=lambda kv: kv[1], reverse=True)
        print(f"  {model}: {ranked}  ({outcome.latency_s * 1000:.0f} ms)")


def _add_macro_avg(df: pd.DataFrame, metric_cols: list[str]) -> pd.DataFrame:
    """Append a Macro Avg. row per model (mean over datasets)."""
    rows = [df]
    for model in df["model"].unique():
        sub = df[df["model"] == model]
        avg = {"model": model, "dataset": "Macro Avg."}
        for col in metric_cols:
            avg[col] = sub[col].mean()
        rows.append(pd.DataFrame([avg]))
    return pd.concat(rows, ignore_index=True)


def _print_comparison(metrics_df: pd.DataFrame, latency_df: pd.DataFrame) -> None:
    """Print a default-004 vs fast-004 delta summary on Macro Avg."""
    if len(config.MODELS) != 2:
        return
    default_m, fast_m = config.MODELS
    macro = metrics_df[metrics_df["dataset"] == "Macro Avg."].set_index("model")
    if default_m not in macro.index or fast_m not in macro.index:
        return

    print("\n=== default vs fast (Macro Avg.) ===")
    key_metric = f"NDCG@{max(config.K_VALUES)}"
    if key_metric in macro.columns:
        d, f = macro.loc[default_m, key_metric], macro.loc[fast_m, key_metric]
        print(f"{key_metric}: default={d:.4f}  fast={f:.4f}  Δ={f - d:+.4f}")

    lat = latency_df.groupby("model")["latency_p50_ms"].mean()
    if default_m in lat.index and fast_m in lat.index:
        d, f = lat[default_m], lat[fast_m]
        print(
            f"Latency P50 (mean over datasets): default={d:.0f}ms  "
            f"fast={f:.0f}ms  Δ={f - d:+.0f}ms ({(f - d) / d * 100:+.0f}%)"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=config.MODELS)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument(
        "--full", action="store_true", help="use the full BEIR dataset set"
    )
    parser.add_argument("--output", default=config.DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--check", action="store_true", help="run API connectivity check and exit"
    )
    args = parser.parse_args()

    from src.ranker import Ranker  # lazy: pulls in the Discovery Engine client

    ranker = Ranker()

    if args.check:
        print("Connectivity check:")
        connectivity_check(ranker)
        return

    if args.datasets:
        datasets = args.datasets
    elif args.full:
        datasets = config.FULL_DATASETS
    else:
        datasets = config.DEFAULT_DATASETS

    os.makedirs(args.output, exist_ok=True)
    metric_rows: list[dict] = []
    latency_rows: list[dict] = []

    for dataset in datasets:
        print(f"\n=== Dataset: {dataset} ===", flush=True)
        corpus, queries, qrels = data.load_dataset(dataset)
        pools = data.build_candidate_pools(corpus, queries, qrels)
        print(f"  {len(pools)} queries with judged pools", flush=True)
        for model in args.models:
            m_row, l_row = evaluate_model_on_dataset(
                ranker, model, dataset, pools, qrels, args.output
            )
            metric_rows.append(m_row)
            latency_rows.append(l_row)

    metrics_df = pd.DataFrame(metric_rows)
    metric_cols = [c for c in metrics_df.columns if c not in ("model", "dataset")]
    metrics_df = _add_macro_avg(metrics_df, metric_cols)
    latency_df = pd.DataFrame(latency_rows)

    metrics_path = os.path.join(args.output, "metrics.csv")
    latency_path = os.path.join(args.output, "latency.csv")
    metrics_df.to_csv(metrics_path, index=False)
    latency_df.to_csv(latency_path, index=False)

    print(f"\nWrote {metrics_path} and {latency_path}")
    print("\n=== Metrics ===")
    print(metrics_df.to_string(index=False))
    print("\n=== Latency ===")
    print(latency_df.to_string(index=False))
    _print_comparison(metrics_df, latency_df)


if __name__ == "__main__":
    main()
