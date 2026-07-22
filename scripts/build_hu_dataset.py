"""Build a translated BEIR-format eval set from a scidocs subset.

Takes the first N query pools of scidocs (sorted by query_id), translates the
queries and the deduplicated pool documents to the target language with Cloud
Translation v3, and writes BEIR-format datasets that src.data.load_dataset can
read:

    datasets/scidocs-en40/       English subset (baseline, same truncation)
    datasets/scidocs-<lang>40/   translation of the same subset

Usage:  .venv/bin/python -m scripts.build_hu_dataset --lang hu vi uz
"""

from __future__ import annotations

import argparse
import json
import os

from google.cloud import translate_v3 as translate

import config
from src import data

N_QUERIES = 40
# Translation cost control: content is truncated before translating; the same
# truncation is applied to the English copy so both sets rank identical text.
MAX_DOC_CHARS = 1000
# v3 translateText caps a request at ~30k code points across all contents.
MAX_CHARS_PER_REQUEST = 25000


def translate_texts(
    client, parent: str, texts: list[str], target_lang: str
) -> list[str]:
    out: list[str] = []
    batch: list[str] = []
    batch_chars = 0

    def flush():
        nonlocal batch, batch_chars
        if not batch:
            return
        resp = client.translate_text(
            parent=parent,
            contents=batch,
            mime_type="text/plain",
            source_language_code="en",
            target_language_code=target_lang,
        )
        out.extend(t.translated_text for t in resp.translations)
        print(f"  translated {len(out)}/{len(texts)}", flush=True)
        batch, batch_chars = [], 0

    for text in texts:
        text = text or " "  # API rejects empty strings
        if batch_chars + len(text) > MAX_CHARS_PER_REQUEST:
            flush()
        batch.append(text)
        batch_chars += len(text)
    flush()
    return out


def write_beir(path: str, docs: dict[str, tuple[str, str]],
               queries: dict[str, str], qrels_rows: list[tuple[str, str, int]]):
    os.makedirs(os.path.join(path, "qrels"), exist_ok=True)
    with open(os.path.join(path, "corpus.jsonl"), "w") as f:
        for doc_id, (title, text) in docs.items():
            f.write(json.dumps(
                {"_id": doc_id, "title": title, "text": text}, ensure_ascii=False
            ) + "\n")
    with open(os.path.join(path, "queries.jsonl"), "w") as f:
        for qid, text in queries.items():
            f.write(json.dumps({"_id": qid, "text": text}, ensure_ascii=False) + "\n")
    with open(os.path.join(path, "qrels", "test.tsv"), "w") as f:
        f.write("query-id\tcorpus-id\tscore\n")
        for qid, doc_id, rel in qrels_rows:
            f.write(f"{qid}\t{doc_id}\t{rel}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", nargs="+", default=["hu"],
                        help="target language codes, e.g. hu vi uz")
    args = parser.parse_args()

    corpus, queries, qrels = data.load_dataset("scidocs")
    pools = data.build_candidate_pools(corpus, queries, qrels)
    pools.sort(key=lambda p: p.query_id)
    subset = pools[:N_QUERIES]

    sub_queries = {p.query_id: p.query for p in subset}
    sub_docs: dict[str, tuple[str, str]] = {}
    for p in subset:
        for r in p.records:
            sub_docs.setdefault(r.id, (r.title, r.content[:MAX_DOC_CHARS]))
    qrels_rows = [
        (p.query_id, doc_id, rel)
        for p in subset
        for doc_id, rel in qrels[p.query_id].items()
        if doc_id in sub_docs
    ]
    print(f"subset: {len(sub_queries)} queries, {len(sub_docs)} unique docs")

    write_beir("datasets/scidocs-en40", sub_docs, sub_queries, qrels_rows)
    print("wrote datasets/scidocs-en40")

    client = translate.TranslationServiceClient()
    parent = f"projects/{config.get_project_id()}/locations/global"
    doc_ids = list(sub_docs)
    qids = list(sub_queries)

    for lang in args.lang:
        out_dir = f"datasets/scidocs-{lang}40"
        if os.path.isdir(out_dir):
            print(f"{out_dir} already exists, skipping")
            continue
        titles = translate_texts(
            client, parent, [sub_docs[d][0] for d in doc_ids], lang
        )
        print(f"[{lang}] titles done")
        contents = translate_texts(
            client, parent, [sub_docs[d][1] for d in doc_ids], lang
        )
        print(f"[{lang}] contents done")
        tr_queries = translate_texts(
            client, parent, [sub_queries[q] for q in qids], lang
        )
        docs = {d: (titles[i], contents[i]) for i, d in enumerate(doc_ids)}
        qs = {q: tr_queries[i] for i, q in enumerate(qids)}
        write_beir(out_dir, docs, qs, qrels_rows)
        print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
