# semantic-ranker Model Comparison Report

**Task:** Compare Vertex AI Ranking API (Discovery Engine) reranking models
**semantic-ranker-default-004** (accuracy-oriented) vs **semantic-ranker-fast-004**
(latency-oriented) on the BEIR benchmark.

**Date:** 2026-07-03
**Location / config:** `global`, `default_ranking_config`

---

## 1. Executive Summary

On easy-to-medium reranking tasks, **fast-004 matches default-004's quality while
cutting latency by ~30–40%** — a free win. But on a hard task (`scidocs`, large and
semantically dense candidate pools), **fast-004's NDCG@10 collapses by ~14 points**
(0.875 → 0.734) for only a ~35% latency saving.

**Recommendation:**

| Scenario | Model |
|---|---|
| Online / low-latency, moderately distinguishable queries | **fast-004** |
| High-precision, hard tail ranking, semantically similar candidates | **default-004** |

The decisive factor is *how hard your data is*. Validate on your own labeled set
before committing (see §7).

---

## 2. Methodology

We follow the methodology of Google's official
[`ranking_api_beir_evaluation`](https://github.com/GoogleCloudPlatform/generative-ai/blob/main/search/ranking-api/ranking_api_beir_evaluation.ipynb)
notebook:

- For each query, the **candidate pool = all documents with a relevance judgment
  (qrels)** — positives and negatives. Each model reranks this pool.
- This is **fully offline**: no first-stage retriever (BM25 / Elasticsearch) is
  needed, which isolates the reranker's behaviour from retrieval noise and keeps
  the comparison reproducible.
- Records are truncated to ~1024 tokens (the 004 models' per-record limit) so
  latency is measured on comparable inputs.
- API requests are batched to the 200-records-per-request limit and client-side
  throttled to stay under the 500 req/min/project quota.

### Datasets

| Dataset | Domain | Queries (judged pools) | Difficulty |
|---|---|---|---|
| scifact | Scientific claim verification | 300 | Easy |
| nfcorpus | Medical IR | 323 | Medium |
| scidocs | Scientific document similarity | 1000 | Hard |

### Metrics

- **NDCG@k** (Normalized Discounted Cumulative Gain) — primary ranking-quality
  metric, via `pytrec_eval` (same convention as official BEIR/trec_eval).
- **Recall@k**, **MRR@k** — supporting metrics.
- **Latency** — per-query wall-clock P50 / P95 / mean around `client.rank`
  (throttle wait excluded).
- **Requests** — total API calls, as a cost proxy (Ranking API is billed per
  request).

#### How to read NDCG@10

NDCG@10 measures how well the top-10 ordering matches the *ideal* ordering,
scored 0–1 (higher = better):

- Relevant documents contribute **gain**; the gain is **discounted** by position
  (a relevant doc at rank 1 counts far more than at rank 10).
- The score is **normalized** by the ideal ranking (IDCG), so **1.000 = a perfect
  top-10 ordering**.
- A dataset scoring 1.000 for both models (e.g. `scifact`) means the task is too
  easy to separate the models — the discriminating signal lives in the harder
  datasets.

---

## 3. Results — Ranking Quality

### NDCG@10 (primary)

| Dataset | default-004 | fast-004 | Δ (fast − default) |
|---|---|---|---|
| scifact (easy) | **1.0000** | **1.0000** | 0.0000 |
| nfcorpus (medium) | 0.9707 | 0.9651 | −0.0056 (−0.6%) |
| scidocs (hard) | **0.8746** | **0.7338** | **−0.1408 (−16.1%)** |
| **Macro Avg.** | **0.9484** | **0.8996** | **−0.0488 (−5.1%)** |

### Full metric table (Macro Avg. over 3 datasets)

| Metric | default-004 | fast-004 |
|---|---|---|
| NDCG@1 | 0.9678 | 0.9561 |
| NDCG@3 | 0.9503 | 0.9248 |
| NDCG@5 | 0.9217 | 0.8863 |
| NDCG@10 | 0.9484 | 0.8996 |
| Recall@10 | 0.8318 | 0.7681 |
| MRR@10 | 0.9887 | 0.9878 |

Observation: at low cutoffs (NDCG@1, MRR@10) the two models are close — both put
*a* relevant doc near the top. The gap widens at NDCG@10 / Recall@10, i.e.
**fast-004 loses quality in the tail of the ranking**, most severely on `scidocs`.

---

## 4. Results — Latency & Cost

| Dataset | Model | Queries | Requests | P50 (ms) | P95 (ms) | Mean (ms) |
|---|---|---|---|---|---|---|
| nfcorpus | default-004 | 323 | 342 | 54.7 | 105.9 | 61.0 |
| nfcorpus | fast-004 | 323 | 342 | 35.2 | 66.0 | 41.3 |
| scifact | default-004 | 300 | 300 | 38.6 | 53.4 | 40.7 |
| scifact | fast-004 | 300 | 300 | 30.5 | 33.8 | 31.0 |
| scidocs | default-004 | 1000 | 1000 | 55.7 | 84.3 | 65.6 |
| scidocs | fast-004 | 1000 | 1000 | 36.1 | 41.1 | 40.5 |

**Latency summary (mean over datasets):** default P50 ≈ 50 ms, fast P50 ≈ 34 ms →
**fast is ~32% faster at P50, and up to ~49% faster at P95** (nfcorpus). Request
counts (cost) are identical between models — the tradeoff is purely quality vs
speed, not price.

---

## 5. Analysis

- **scifact (easy):** identical NDCG@10 = 1.000. The task can't separate the
  models; fast-004 wins on latency alone.
- **nfcorpus (medium):** near-identical quality (−0.6%), fast-004 ~36% faster.
  Clear win for fast-004.
- **scidocs (hard):** fast-004 drops **16%** on NDCG@10 and **~22%** on Recall@10.
  When candidates are numerous and semantically close, the fast model's cheaper
  scoring can't resolve fine-grained relevance ordering. Here the latency saving
  does not justify the quality loss for precision-sensitive use cases.

The consistent pattern: **the harder / denser the candidate pool, the larger
fast-004's quality penalty.** Latency savings are roughly constant (~30–40%)
regardless of difficulty.

---

## 6. Recommendation

- **Default to fast-004** for latency-sensitive online serving where queries are
  reasonably distinguishable (your data resembles scifact/nfcorpus).
- **Use default-004** for offline / high-precision pipelines, or whenever the
  candidate set is large and semantically similar (your data resembles scidocs).
- Because request cost is identical, if latency is not a constraint (e.g. batch
  reranking), **default-004 is the safe choice** — you get the quality with no
  extra spend.

---

## 7. Next Steps

1. **Validate on your own labeled data.** BEIR is generic English; your domain
   may behave like scifact (fast is fine) or scidocs (fast is not). This is the
   single most decision-relevant experiment.
2. Optionally run the full BEIR set (`--full`: adds trec-covid, webis-touche2020,
   dbpedia-entity) for a broader average.

---

## 8. Reproduction

```bash
pip install -r requirements.txt
# GCP VM with attached service account → ADC + project id are automatic.
python -m src.evaluate --check              # connectivity
python -m src.evaluate                       # this report's 3 datasets
```

Raw per-query scores and CSVs are written under `results/` (gitignored). See the
[README](../README.md) for full setup, quota, and configuration details.
