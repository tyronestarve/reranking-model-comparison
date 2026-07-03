"""Central configuration for the semantic-ranker comparison.

Values that identify your Google Cloud project are read from the environment so
the code can be committed without leaking anything. Set at least PROJECT_ID:

    export PROJECT_ID=my-gcp-project
"""

import os

# --- Google Cloud / Ranking API -------------------------------------------------
# PROJECT_ID is resolved lazily (see get_project_id) so that importing this module
# does not fail in contexts that don't touch the API (e.g. running unit tests on
# the metrics code).
LOCATION = "global"
RANKING_CONFIG = "default_ranking_config"

# --- Models under comparison ----------------------------------------------------
MODELS = [
    "semantic-ranker-default-004",  # accuracy-oriented, current generation
    "semantic-ranker-fast-004",  # latency-oriented, current generation
]

# --- Datasets -------------------------------------------------------------------
# Small set for quick iteration; FULL_DATASETS mirrors Google's official BEIR
# notebook for a comprehensive run (opt in with --full).
DEFAULT_DATASETS = ["nfcorpus", "scifact", "scidocs"]
FULL_DATASETS = [
    "nfcorpus",
    "scifact",
    "scidocs",
    "trec-covid",
    "webis-touche2020",
    "dbpedia-entity",
]

# --- Evaluation parameters ------------------------------------------------------
K_VALUES = [1, 3, 5, 10]

# API hard limits (see docs.cloud.google.com/generative-ai-app-builder/docs/ranking)
MAX_RECORDS_PER_REQUEST = 200
# Client-side throttle to stay under the RankPerMinutePerProject quota
# (default 500 req/min ≈ 8.3/s). We target a bit below that for headroom.
# Raise this if you have been granted a higher quota.
RATE_LIMIT_QPS = 7.0
# 004-generation models support 1024 tokens per record. We truncate proactively
# (via a chars-per-token heuristic) so that latency is measured on comparable
# inputs rather than on content the API would silently drop.
MAX_CONTENT_TOKENS = 1024
CHARS_PER_TOKEN = 4  # rough heuristic; ~4 chars/token for English-ish text

# --- Output ---------------------------------------------------------------------
DEFAULT_OUTPUT_DIR = "results"


def get_project_id() -> str:
    """Resolve the GCP project id.

    Prefers the PROJECT_ID env var; otherwise falls back to Application Default
    Credentials (works out of the box on a GCP VM with an attached service
    account, via the metadata server).
    """
    project_id = os.environ.get("PROJECT_ID")
    if project_id:
        return project_id

    try:
        import google.auth

        _, adc_project = google.auth.default()
    except Exception as exc:  # pragma: no cover - depends on runtime env
        raise RuntimeError(
            "Could not resolve a project id: PROJECT_ID is unset and "
            f"Application Default Credentials lookup failed ({exc}). "
            "Set `export PROJECT_ID=<your-gcp-project>` or configure ADC."
        ) from exc

    if not adc_project:
        raise RuntimeError(
            "PROJECT_ID is unset and ADC did not report a project. "
            "Set `export PROJECT_ID=<your-gcp-project>`."
        )
    return adc_project
