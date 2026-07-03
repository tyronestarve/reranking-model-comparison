# semantic-ranker Model Comparison

Reproducible benchmark comparing Vertex AI Ranking API (Discovery Engine)
reranking models on the [BEIR](https://github.com/beir-cellar/beir) benchmark:

- **semantic-ranker-default-004** — accuracy-oriented (current generation)
- **semantic-ranker-fast-004** — latency-oriented (current generation)

Methodology mirrors Google's official
[`ranking_api_beir_evaluation`](https://github.com/GoogleCloudPlatform/generative-ai/blob/main/search/ranking-api/ranking_api_beir_evaluation.ipynb)
notebook: for each query, only the judged documents (qrels) are reranked — fully
offline, no first-stage retriever needed. We report ranking quality (NDCG@k,
Recall@k, MRR@k via `pytrec_eval`), latency (P50/P95/mean per query), and request
count (cost proxy).

## Prerequisites

```bash
pip install -r requirements.txt
```

Authentication uses Application Default Credentials. On a GCP VM with an
attached service account, this works automatically via the metadata server — no
login needed. Elsewhere, run `gcloud auth application-default login`.

The project id is taken from `PROJECT_ID` if set, otherwise inferred from ADC.
Override only if you want a different project:

```bash
export PROJECT_ID=<your-gcp-project>   # optional on a GCP VM
```

Also ensure (one-time, per project):

- `discoveryengine.googleapis.com` is enabled.
- The service account has Discovery Engine access (e.g. `roles/discoveryengine.viewer`).

## Usage

```bash
# API connectivity check (official 3-doc example) — do this first
python -m src.evaluate --check

# Smoke test on the smallest dataset
python -m src.evaluate --datasets nfcorpus

# Default: small dataset set (nfcorpus, scifact, scidocs), both models
python -m src.evaluate

# Full BEIR set (slow, consumes quota)
python -m src.evaluate --full
```

## Output (under `results/`)

| File | Contents |
|---|---|
| `metrics.csv` | model × dataset → NDCG@k / Recall@k / MRR@k, plus per-model `Macro Avg.` |
| `latency.csv` | model × dataset → P50/P95/mean latency (ms), total requests |
| `raw/<dataset>/<model>.json` | raw predicted scores per query, for inspection |

The run also prints a `default vs fast` delta summary (quality Δ, latency Δ).

## Notes

- Records are truncated to ~1024 tokens (the 004 models' limit) so latency is
  measured on comparable inputs.
- API requests are batched to 200 records each; quota/transient errors are
  retried with exponential backoff.
- **Rate limiting:** the Ranking API defaults to **500 requests/min/project**
  (`RankPerMinutePerProject`). The client throttles to `RATE_LIMIT_QPS` in
  `config.py` (default 7/s) to stay under it. Raise this only if your project
  has a higher quota; larger datasets (e.g. `scidocs`, ~1000 queries) otherwise
  hit `RESOURCE_EXHAUSTED`.
- Adjust models, datasets, and `K_VALUES` in `config.py`.
