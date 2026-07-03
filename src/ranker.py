"""Thin wrapper around the Vertex AI Ranking API (Discovery Engine).

Handles: request construction, batching to the 200-records-per-request limit,
per-call latency measurement, and retry-with-backoff on quota/transient errors.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from google.api_core.exceptions import ResourceExhausted, ServiceUnavailable
from google.cloud import discoveryengine_v1 as discoveryengine
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

import config
from src.data import Record


@dataclass
class RankOutcome:
    """Result of reranking one query's pool."""

    scores: dict[str, float]  # doc_id -> relevance score
    latency_s: float  # total wall-clock across all batches for this query
    n_requests: int  # number of API calls made


class Ranker:
    def __init__(self, project_id: str | None = None):
        project_id = project_id or config.get_project_id()
        self._client = discoveryengine.RankServiceClient()
        self._ranking_config = self._client.ranking_config_path(
            project=project_id,
            location=config.LOCATION,
            ranking_config=config.RANKING_CONFIG,
        )
        # Client-side rate limiting to respect the per-minute request quota.
        self._min_interval = (
            1.0 / config.RATE_LIMIT_QPS if config.RATE_LIMIT_QPS else 0.0
        )
        self._next_allowed = 0.0

    def _throttle(self) -> None:
        """Block until enough time has passed since the previous request."""
        if self._min_interval <= 0:
            return
        now = time.monotonic()
        wait = self._next_allowed - now
        if wait > 0:
            time.sleep(wait)
            now = time.monotonic()
        self._next_allowed = now + self._min_interval

    @retry(
        retry=retry_if_exception_type((ResourceExhausted, ServiceUnavailable)),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        stop=stop_after_attempt(6),
        reraise=True,
    )
    def _rank_batch(
        self, query: str, records: list[discoveryengine.RankingRecord], model: str
    ) -> tuple[dict[str, float], float]:
        request = discoveryengine.RankRequest(
            ranking_config=self._ranking_config,
            model=model,
            query=query,
            records=records,
            ignore_record_details_in_response=True,
        )
        # Throttle before timing so the wait is excluded from measured latency.
        self._throttle()
        start = time.perf_counter()
        response = self._client.rank(request=request)
        latency = time.perf_counter() - start
        scores = {r.id: round(r.score, 4) for r in response.records}
        return scores, latency

    def rank(self, query: str, records: list[Record], model: str) -> RankOutcome:
        """Rerank a query's records, batching to the API's per-request limit."""
        all_scores: dict[str, float] = {}
        total_latency = 0.0
        n_requests = 0

        for start in range(0, len(records), config.MAX_RECORDS_PER_REQUEST):
            chunk = records[start : start + config.MAX_RECORDS_PER_REQUEST]
            api_records = [
                discoveryengine.RankingRecord(
                    id=rec.id, title=rec.title, content=rec.content
                )
                for rec in chunk
            ]
            scores, latency = self._rank_batch(query, api_records, model)
            all_scores.update(scores)
            total_latency += latency
            n_requests += 1

        return RankOutcome(
            scores=all_scores, latency_s=total_latency, n_requests=n_requests
        )
