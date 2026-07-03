"""BEIR dataset loading and candidate-pool construction.

We follow the methodology of Google's official ranking_api_beir_evaluation
notebook: for each query we rerank only the documents that carry a relevance
judgment (qrels). This is fully offline — no first-stage retriever (BM25 /
Elasticsearch) is required — which keeps the comparison reproducible and isolates
the reranker's behaviour from retrieval noise.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import config

BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"


@dataclass
class Record:
    id: str
    title: str
    content: str


@dataclass
class QueryPool:
    """One query plus the pool of judged documents to rerank."""

    query_id: str
    query: str
    records: list[Record] = field(default_factory=list)


def _truncate(text: str) -> str:
    """Truncate content to the model's per-record token budget.

    Uses a coarse chars-per-token heuristic. The API would truncate anything
    over the limit anyway; doing it here keeps latency measured on comparable
    input sizes across models.
    """
    max_chars = config.MAX_CONTENT_TOKENS * config.CHARS_PER_TOKEN
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


def download_dataset(dataset: str, data_root: str = "datasets") -> str:
    """Download and unzip a BEIR dataset, returning its local path.

    No-op if the dataset is already present.
    """
    from beir import util  # lazy: only needed when actually downloading

    os.makedirs(data_root, exist_ok=True)
    data_path = os.path.join(data_root, dataset)
    if not os.path.isdir(data_path):
        util.download_and_unzip(BEIR_URL.format(dataset), data_root)
    return data_path


def load_dataset(dataset: str, split: str = "test", data_root: str = "datasets"):
    """Load a BEIR dataset. Returns (corpus, queries, qrels).

    Falls back to the 'train' split when 'test' is unavailable for the dataset.
    """
    from beir.datasets.data_loader import GenericDataLoader  # lazy import

    data_path = download_dataset(dataset, data_root)
    try:
        return GenericDataLoader(data_folder=data_path).load(split=split)
    except ValueError:
        # Some BEIR datasets ship only a train split.
        return GenericDataLoader(data_folder=data_path).load(split="train")


def build_candidate_pools(corpus, queries, qrels) -> list[QueryPool]:
    """Build a rerank pool per query from judged documents.

    Only queries that have judgments present in the loaded corpus are kept.
    """
    pools: list[QueryPool] = []
    for query_id, judged in qrels.items():
        if query_id not in queries:
            continue
        records: list[Record] = []
        for doc_id in judged:
            doc = corpus.get(doc_id)
            if doc is None:
                continue
            records.append(
                Record(
                    id=doc_id,
                    title=doc.get("title", "") or "",
                    content=_truncate(doc.get("text", "") or ""),
                )
            )
        if records:
            pools.append(
                QueryPool(query_id=query_id, query=queries[query_id], records=records)
            )
    return pools
