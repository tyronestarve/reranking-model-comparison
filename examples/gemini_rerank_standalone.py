"""Standalone Gemini LLM reranker — drop-in replacement for the Ranking API.

Route A: keep your existing first-stage retrieval, swap the rerank call.
No RAG Engine, no corpus, no endpoint deployment — one generate_content call
reranks the whole candidate pool.

Requirements:  pip install google-genai
Auth:          Application Default Credentials with Vertex AI access
               (roles/aiplatform.user on the project).

Validated on Hungarian / Vietnamese / Uzbek (2026-07, scidocs subset):
    gemini-3.6-flash       NDCG@10 ~0.95 on all three (lossless vs English)
    gemini-3.5-flash-lite  NDCG@10 0.84-0.88, P50 latency ~1.5 s
"""

from __future__ import annotations

from dataclasses import dataclass

from google import genai
from google.genai import types

PROMPT = """You are a search relevance ranker. Given a query and a list of documents \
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


@dataclass
class Doc:
    id: str
    title: str
    content: str


def rerank(
    client: genai.Client,
    query: str,
    docs: list[Doc],
    model: str = "gemini-3.5-flash-lite",
    top_n: int | None = None,
) -> list[tuple[Doc, float]]:
    """Rerank docs against query; returns (doc, score) sorted by score desc."""
    import json

    docs_block = "\n".join(
        f"[{i + 1}] {d.title}\n{d.content}" for i, d in enumerate(docs)
    )
    resp = client.models.generate_content(
        model=model,
        contents=PROMPT.format(query=query, docs=docs_block),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=RESPONSE_SCHEMA,
            temperature=0.0,
        ),
    )

    raw: dict[int, float] = {}
    for entry in json.loads(resp.text):
        idx = int(entry["i"]) - 1
        if 0 <= idx < len(docs):
            raw[idx] = float(entry["s"])

    # Any doc the model skipped scores below everything it returned.
    floor = min(raw.values(), default=0.0) - 1.0
    scored = sorted(
        ((d, raw.get(i, floor)) for i, d in enumerate(docs)),
        key=lambda pair: pair[1],
        reverse=True,
    )
    return scored[:top_n] if top_n else scored


if __name__ == "__main__":
    # Newest Gemini models are served from the global endpoint.
    client = genai.Client(vertexai=True, location="global")

    docs = [
        Doc("1", "Ikrek csillagkép", "Az Ikrek egy csillagkép az éjszakai égbolton."),
        Doc("2", "Gemini modell", "A Gemini a Google fejlett nagy nyelvi modellje."),
        Doc("3", "Ikrek horoszkóp", "Az Ikrek csillagjegy két alakot ábrázol."),
    ]
    for doc, score in rerank(client, "Mi az a Google Gemini?", docs):
        print(f"{score:6.1f}  {doc.title}")
