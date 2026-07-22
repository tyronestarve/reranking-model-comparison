"""Vertex AI Search feasibility check on the Hungarian corpus.

Creates a structured-data data store + search app, imports the scidocs-hu40
corpus inline, waits until documents are searchable, runs the 40 Hungarian
queries, and scores the returned ranking (run score = 1/rank) against qrels.

Note the methodology difference: the rerankers score a fixed judged pool per
query, while Vertex AI Search retrieves from the whole 1187-doc corpus. Docs
returned outside the judged pool count as non-relevant, which can only hurt
its numbers slightly; judged pools per query are ~30 docs of the same corpus.

Usage:
    env -u GOOGLE_APPLICATION_CREDENTIALS .venv/bin/python -m scripts.vais_hu [--setup|--eval|--cleanup]
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

from google.api_core.exceptions import AlreadyExists, NotFound
from google.cloud import discoveryengine_v1 as de

import config
from src import data, metrics
from src.evaluate import _percentile

DATASET = "scidocs-hu40"
DS_ID = "scidocs-hu40-ds"
ENGINE_ID = "scidocs-hu40-app"
PAGE_SIZE = 50


def _parent(project: str) -> str:
    return f"projects/{project}/locations/global/collections/default_collection"


def setup(project: str) -> None:
    ds_client = de.DataStoreServiceClient()
    try:
        op = ds_client.create_data_store(
            parent=_parent(project),
            data_store_id=DS_ID,
            data_store=de.DataStore(
                display_name="scidocs HU rerank PoC",
                industry_vertical=de.IndustryVertical.GENERIC,
                solution_types=[de.SolutionType.SOLUTION_TYPE_SEARCH],
                content_config=de.DataStore.ContentConfig.NO_CONTENT,
            ),
        )
        op.result(timeout=300)
        print("data store created")
    except AlreadyExists:
        print("data store already exists")

    corpus, _, _ = data.load_dataset(DATASET)
    docs = [
        de.Document(
            id=doc_id,
            json_data=json.dumps(
                {"title": d.get("title", ""), "content": d.get("text", "")},
                ensure_ascii=False,
            ),
        )
        for doc_id, d in corpus.items()
    ]
    doc_client = de.DocumentServiceClient()
    # Inline import accepts at most 100 documents per request.
    for start in range(0, len(docs), 100):
        op = doc_client.import_documents(
            de.ImportDocumentsRequest(
                parent=f"{_parent(project)}/dataStores/{DS_ID}/branches/default_branch",
                inline_source=de.ImportDocumentsRequest.InlineSource(
                    documents=docs[start : start + 100]
                ),
                reconciliation_mode=de.ImportDocumentsRequest.ReconciliationMode.INCREMENTAL,
            )
        )
        result = op.result(timeout=1800)
        print(
            f"imported {min(start + 100, len(docs))}/{len(docs)}, "
            f"errors: {len(result.error_samples)}",
            flush=True,
        )

    engine_client = de.EngineServiceClient()
    try:
        op = engine_client.create_engine(
            parent=_parent(project),
            engine_id=ENGINE_ID,
            engine=de.Engine(
                display_name="scidocs HU search PoC",
                solution_type=de.SolutionType.SOLUTION_TYPE_SEARCH,
                industry_vertical=de.IndustryVertical.GENERIC,
                data_store_ids=[DS_ID],
                search_engine_config=de.Engine.SearchEngineConfig(
                    search_tier=de.SearchTier.SEARCH_TIER_STANDARD,
                ),
            ),
        )
        op.result(timeout=300)
        print("engine created")
    except AlreadyExists:
        print("engine already exists")


def _search_client_and_config(project: str):
    client = de.SearchServiceClient()
    serving_config = (
        f"{_parent(project)}/engines/{ENGINE_ID}/servingConfigs/default_search"
    )
    return client, serving_config


def wait_searchable(project: str, probe_query: str, timeout_s: int = 1800) -> None:
    client, serving_config = _search_client_and_config(project)
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            resp = client.search(
                de.SearchRequest(
                    serving_config=serving_config, query=probe_query, page_size=5
                )
            )
            n = len(list(resp.results))
            if n > 0:
                print("index is serving results")
                return
            print("no results yet, waiting 60s ...", flush=True)
        except (NotFound, Exception) as exc:  # noqa: BLE001 - serving lag throws various
            print(f"not ready ({type(exc).__name__}), waiting 60s ...", flush=True)
        time.sleep(60)
    raise TimeoutError("index never became searchable")


def evaluate(project: str, output: str = "results/hu") -> None:
    _, queries, qrels = data.load_dataset(DATASET)
    client, serving_config = _search_client_and_config(project)

    run: dict[str, dict[str, float]] = {}
    latencies: list[float] = []
    qids = sorted(q for q in qrels if q in queries)[:40]
    for i, qid in enumerate(qids, start=1):
        start = time.perf_counter()
        resp = client.search(
            de.SearchRequest(
                serving_config=serving_config,
                query=queries[qid],
                page_size=PAGE_SIZE,
            )
        )
        page = list(resp.results)[:PAGE_SIZE]
        latencies.append(time.perf_counter() - start)
        run[qid] = {r.document.id: 1.0 / rank
                    for rank, r in enumerate(page, start=1)}
        if i % 10 == 0 or i == len(qids):
            print(f"    [vertex-ai-search / {DATASET}] {i}/{len(qids)}", flush=True)

    metric_row = {"model": "vertex-ai-search", "dataset": DATASET,
                  **metrics.compute_metrics(run, qrels)}
    latency_row = {
        "model": "vertex-ai-search",
        "dataset": DATASET,
        "queries": len(qids),
        "latency_p50_ms": round(_percentile(latencies, 50) * 1000, 1),
        "latency_p95_ms": round(_percentile(latencies, 95) * 1000, 1),
        "latency_mean_ms": round(statistics.mean(latencies) * 1000, 1),
    }
    with open(f"{output}/vais_metrics.json", "w") as f:
        json.dump({"metrics": metric_row, "latency": latency_row}, f, indent=2)
    print(json.dumps(metric_row, indent=2, ensure_ascii=False))
    print(json.dumps(latency_row, indent=2))


def cleanup(project: str) -> None:
    de.EngineServiceClient().delete_engine(
        name=f"{_parent(project)}/engines/{ENGINE_ID}"
    ).result(timeout=300)
    de.DataStoreServiceClient().delete_data_store(
        name=f"{_parent(project)}/dataStores/{DS_ID}"
    ).result(timeout=300)
    print("deleted engine and data store")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()
    project = config.get_project_id()

    if args.cleanup:
        cleanup(project)
        return
    if args.setup:
        setup(project)
        _, queries, _ = data.load_dataset(DATASET)
        wait_searchable(project, next(iter(queries.values())))
    if args.eval:
        evaluate(project)


if __name__ == "__main__":
    main()
