"""Ranking-quality metrics via pytrec_eval.

Computes NDCG@k, Recall@k and MRR from a run (predicted scores) against qrels
(ground-truth judgments). Mirrors the metric conventions used by the official
BEIR evaluation code.
"""

from __future__ import annotations

import config


def compute_metrics(
    run: dict[str, dict[str, float]],
    qrels: dict[str, dict[str, int]],
    k_values: list[int] | None = None,
) -> dict[str, float]:
    """Return averaged metrics keyed like 'NDCG@10', 'Recall@5', 'MRR@10'.

    run:   {query_id: {doc_id: score}}
    qrels: {query_id: {doc_id: relevance}}
    Only queries present in both run and qrels contribute.
    """
    import pytrec_eval  # lazy: heavy C extension, not needed for import-time use

    k_values = k_values or config.K_VALUES

    ndcg_measures = {f"ndcg_cut.{k}" for k in k_values}
    recall_measures = {f"recall.{k}" for k in k_values}
    evaluator = pytrec_eval.RelevanceEvaluator(
        qrels, ndcg_measures | recall_measures
    )
    per_query = evaluator.evaluate(run)
    if not per_query:
        return {}

    results: dict[str, float] = {}
    n = len(per_query)
    for k in k_values:
        results[f"NDCG@{k}"] = (
            sum(q[f"ndcg_cut_{k}"] for q in per_query.values()) / n
        )
        results[f"Recall@{k}"] = (
            sum(q[f"recall_{k}"] for q in per_query.values()) / n
        )
        results[f"MRR@{k}"] = _mrr_at_k(run, qrels, k)
    return results


def _mrr_at_k(
    run: dict[str, dict[str, float]],
    qrels: dict[str, dict[str, int]],
    k: int,
) -> float:
    """Mean reciprocal rank at cutoff k.

    For each query, sort predicted docs by score desc, find the rank of the
    first relevant (relevance > 0) doc within the top-k; RR = 1/rank else 0.
    """
    rr_total = 0.0
    n = 0
    for query_id, doc_scores in run.items():
        if query_id not in qrels:
            continue
        n += 1
        relevant = {d for d, rel in qrels[query_id].items() if rel > 0}
        ranked = sorted(doc_scores.items(), key=lambda kv: kv[1], reverse=True)
        for rank, (doc_id, _) in enumerate(ranked[:k], start=1):
            if doc_id in relevant:
                rr_total += 1.0 / rank
                break
    return rr_total / n if n else 0.0
