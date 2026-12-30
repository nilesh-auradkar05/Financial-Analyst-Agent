"""Build a benchmark index from an evidence release's SEC filing chunks (FR.2).

Run under the arm's settings (EMBEDDING_*): the release's filings are chunked as the live
ingestion chunks them and written to `--collection`, with the chunk text or the contextual header
(`header_v1`) as the text that is embedded. Only bench indexes (`sec_filings_bench_*`) are written.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, get_args

from app.components.retrieval.opensearch_store import OpenSearchVectorStore
from evaluation.retrieval_diagnostics import rebuild_chunks

BENCH_PREFIX = "sec_filings_bench_"
IndexText = Literal["chunk", "header_v1"]


def _refuse_live_index(collection: str) -> None:
    if not collection.startswith(BENCH_PREFIX):
        raise ValueError(f"refusing to write {collection!r}: only {BENCH_PREFIX}* indexes are built")


def build_release_index(
    release_id: str,
    store: Any,
    *,
    index_text: IndexText,
    registry_root: Path = Path("artifacts/dataops"),
    collection: str,
) -> int:
    """Write the release's chunks through `store` into `collection`; return the count written."""
    _refuse_live_index(collection)
    chunks = rebuild_chunks(release_id, registry_root=registry_root, index_text=index_text)
    return int(store.add_documents(list(chunks.values())))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--index-text", required=True, choices=get_args(IndexText))
    args = parser.parse_args(argv)

    try:
        _refuse_live_index(args.collection)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    store = OpenSearchVectorStore(index_name=args.collection)
    written = build_release_index(
        args.release, store, index_text=args.index_text, collection=args.collection
    )
    print(f"{args.collection}: {written} chunks written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
