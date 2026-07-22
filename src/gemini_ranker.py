"""LLM-based listwise reranker on Vertex AI Gemini.

One generate_content call per query: the model receives the query and the
numbered candidate documents and returns a 0-100 relevance score per document
as structured JSON. Interface mirrors src.ranker.Ranker.rank so the same
evaluation loop works for both.
"""

from __future__ import annotations

import json
import time

from google import genai
from google.genai import types
from tenacity import retry, stop_after_attempt, wait_exponential

import config
from src.data import Record
from src.ranker import RankOutcome

LOCATION = "global"

PROMPT_TEMPLATE = """You are a search relevance ranker. Given a query and a list of documents \
(any language), score how relevant each document is to the query on a 0-100 scale \
(100 = perfectly answers the query, 0 = unrelated). Judge by meaning, not keyword overlap.

Query: {query}

Documents:
{docs}

Return a JSON array with one entry per document: {{"i": <document number>, "s": <score 0-100>}}. \
Include every document exactly once."""

RESPONSE_SCHEMA = types.Schema(
    type=types.Type.ARRAY,
    items=types.Schema(
        type=types.Type.OBJECT,
        properties={
            "i": types.Schema(type=types.Type.INTEGER),
            "s": types.Schema(type=types.Type.NUMBER),
        },
        required=["i", "s"],
    ),
)


class GeminiRanker:
    def __init__(self, project_id: str | None = None):
        self._client = genai.Client(
            vertexai=True,
            project=project_id or config.get_project_id(),
            location=LOCATION,
        )

    @retry(wait=wait_exponential(min=2, max=60), stop=stop_after_attempt(5), reraise=True)
    def _call(self, model: str, prompt: str) -> tuple[str, float]:
        start = time.perf_counter()
        resp = self._client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=RESPONSE_SCHEMA,
                temperature=0.0,
            ),
        )
        latency = time.perf_counter() - start
        return resp.text, latency

    def rank(self, query: str, records: list[Record], model: str) -> RankOutcome:
        docs_block = "\n".join(
            f"[{i + 1}] {r.title}\n{r.content}" for i, r in enumerate(records)
        )
        prompt = PROMPT_TEMPLATE.format(query=query, docs=docs_block)
        text, latency = self._call(model, prompt)

        raw = {}
        for entry in json.loads(text):
            idx = int(entry["i"]) - 1
            if 0 <= idx < len(records):
                raw[idx] = float(entry["s"])

        # Missing docs score below everything returned; a tiny position-based
        # epsilon breaks ties deterministically.
        floor = min(raw.values(), default=0.0) - 1.0
        scores = {
            r.id: round(raw.get(i, floor) - i * 1e-4, 4)
            for i, r in enumerate(records)
        }
        return RankOutcome(scores=scores, latency_s=latency, n_requests=1)
