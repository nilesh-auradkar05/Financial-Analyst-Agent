"""Trace: docs/test-plan.md §6 "Release index builder (FR.2, U)"; retrieval-benchmark §7f.

`evaluation/build_release_index.py` writes a release's SEC filing chunks through the store's
`add_documents`. The release is built through the real dataops APIs under tmp_path; the store is
a recording fake at the retrieval boundary. Expected chunks come from `rebuild_chunks` (the
existing, tested rebuild of the same release) and the header from the payload built here.
"""

from __future__ import annotations

import importlib
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from app.components.retrieval.vector_store import IndexDocument
from dataops.evidence_release import create_evidence_release
from dataops.snapshot_writer import EvidenceSnapshotWriter
from evaluation.retrieval_diagnostics import rebuild_chunks
from tests.embedding_arms import isolate_environment

RELEASE_ID = "alpha-evidence:0.2.0"
BENCH_COLLECTION = "sec_filings_bench_alpha_evidence_0_2_0__fake-embed-16__header_v1"
NOT_BENCH_COLLECTIONS = [
    "sec_filings",
    "sec_filings__foundry-cohere-cohere-embed-v5-fast-1024",
    "sec_filings__foundry-cohere-cohere-embed-v5-fast-1024__header-v1",
    "other_index",
]
NOT_BENCH_IDS = ["live base", "live arm", "live arm header index", "unrelated"]
FETCHED_AT = datetime(2026, 12, 29, tzinfo=timezone.utc)
SECTION_NAMES = {
    "business": "Item 1. Business",
    "risk_factors": "Item 1A. Risk Factors",
    "md&a": "Item 7. Management's Discussion and Analysis",
    "market_risk": "Item 7A Quantitative and Qualitative Disclosures About Market Risk",
}
ITEM_TITLE = {
    "business": "Item 1. Business",
    "risk_factors": "Item 1A. Risk Factors",
    "md&a": (
        "Item 7. Management's Discussion and Analysis of Financial Condition and Results of "
        "Operations"
    ),
    "market_risk": "Item 7A. Quantitative and Qualitative Disclosures About Market Risk",
}
FILINGS = [
    {
        "ticker": "AAPL",
        "company_name": "Apple Inc.",
        "report_date": "2025-09-27",
        "accession_number": "0000320193-25-000079",
        "cik": "0000320193",
    },
    {
        "ticker": "MSFT",
        "company_name": "Microsoft Corporation",
        "report_date": "2025-06-30",
        "accession_number": "0000789019-25-000100",
        "cik": "0000789019",
    },
]


class RecordingStore:
    """Stands in for the vector store: keeps what is written, returns the count written."""

    def __init__(self) -> None:
        self.documents: list[IndexDocument] = []

    def add_documents(self, documents: list[IndexDocument]) -> int:
        self.documents.extend(documents)
        return len(documents)


def _module() -> Any:
    return importlib.import_module("evaluation.build_release_index")


def _payload(filing: dict[str, str]) -> dict[str, Any]:
    return {
        "cik": filing["cik"],
        "accession_number": filing["accession_number"],
        "filing_type": "10-K",
        "filing_date": "2025-10-31",
        "report_date": filing["report_date"],
        "primary_document": f"{filing['ticker'].lower()}-10k.htm",
        "company_name": filing["company_name"],
        "ticker": filing["ticker"],
        "sections": {
            name: {
                "content": " ".join(
                    f"{filing['ticker']} {key} sentence {n} describes the filing."
                    for n in range(120)
                )
            }
            for key, name in SECTION_NAMES.items()
        },
    }


@pytest.fixture
def registry_root(tmp_path: Path) -> Path:
    snapshot_root = tmp_path / "snapshots"
    root = tmp_path / "registry"
    writer = EvidenceSnapshotWriter(snapshot_root)
    for filing in FILINGS:
        writer.write_json(
            source_type="sec_filing",
            ticker=filing["ticker"],
            natural_key=filing["accession_number"],
            payload=_payload(filing),
            fetcher_name="sec_filing_fetcher",
            fetcher_version="1",
            fetched_at=FETCHED_AT,
        )
        writer.write_json(
            source_type="news_article",
            ticker=filing["ticker"],
            natural_key=f"https://news.example.com/{filing['ticker'].lower()}",
            payload={"title": f"{filing['ticker']} news", "snippet": "Services revenue rose."},
            fetcher_name="news_article_fetcher",
            fetcher_version="1",
            fetched_at=FETCHED_AT,
        )
    create_evidence_release(
        dataset_name="alpha-evidence",
        dataset_version="0.2.0",
        snapshot_root=snapshot_root,
        registry_root=root,
        tickers=[filing["ticker"] for filing in FILINGS],
        required_source_types=["news_article", "sec_filing"],
    )
    return root


def _build(store: RecordingStore, registry_root: Path, index_text: str, **kwargs: Any) -> int:
    written: int = _module().build_release_index(
        RELEASE_ID,
        store,
        index_text=index_text,
        registry_root=registry_root,
        collection=kwargs.pop("collection", BENCH_COLLECTION),
        **kwargs,
    )
    return written


def test_chunk_index_writes_the_release_chunks_without_embedding_text(registry_root: Path) -> None:
    """test-plan §6 Release index builder: the chunk IDs and texts equal `rebuild_chunks`;
    reports the number of chunks written (`index_text="chunk"`)."""
    expected = rebuild_chunks(RELEASE_ID, registry_root=registry_root)
    store = RecordingStore()

    written = _build(store, registry_root, "chunk")

    assert len(expected) > len(FILINGS) * len(SECTION_NAMES)
    assert written == len(store.documents) == len(expected)
    assert {doc.id: doc.text for doc in store.documents} == {
        chunk_id: doc.text for chunk_id, doc in expected.items()
    }
    for document in store.documents:
        assert document.embedding_text is None
        assert "index_text" not in document.metadata


def test_header_index_writes_the_same_chunks_with_the_header_as_embedding_text(
    registry_root: Path,
) -> None:
    """test-plan §6 Release index builder: `header_v1` chunks have the same IDs and texts,
    `embedding_text` = header + blank line + text, metadata `index_text` = `header_v1`."""
    expected = rebuild_chunks(RELEASE_ID, registry_root=registry_root)
    by_ticker = {filing["ticker"]: filing for filing in FILINGS}
    store = RecordingStore()

    written = _build(store, registry_root, "header_v1")

    assert written == len(store.documents) == len(expected)
    assert {doc.id: doc.text for doc in store.documents} == {
        chunk_id: doc.text for chunk_id, doc in expected.items()
    }
    assert {doc.metadata["ticker"] for doc in store.documents} == set(by_ticker)
    for document in store.documents:
        filing = by_ticker[document.metadata["ticker"]]
        header = (
            f"{filing['company_name']} 10-K for the fiscal year ended {filing['report_date']}. "
            f"{ITEM_TITLE[document.metadata['section_key']]}."
        )
        assert document.embedding_text == f"{header}\n\n{document.text}"
        assert document.metadata["index_text"] == "header_v1"


@pytest.mark.parametrize("index_text", ["chunk", "header_v1"])
@pytest.mark.parametrize("collection", NOT_BENCH_COLLECTIONS, ids=NOT_BENCH_IDS)
def test_a_collection_that_is_not_a_bench_index_is_refused_before_any_write(
    registry_root: Path, index_text: str, collection: str
) -> None:
    """test-plan §6 Release index builder: only names starting `sec_filings_bench_` are written;
    any other name, `sec_filings` and the live arm indexes included, is refused before any
    write (amended 2026-12-30, FR.2 B)."""
    store = RecordingStore()

    with pytest.raises(ValueError, match=re.escape(collection)):
        _build(store, registry_root, index_text, collection=collection)

    assert store.documents == []


def test_a_bench_index_that_starts_with_the_live_name_is_not_refused(registry_root: Path) -> None:
    """test-plan §6 Release index builder (boundary: `sec_filings_bench_` names are written
    although they begin with the live base name)."""
    store = RecordingStore()

    written = _build(store, registry_root, "chunk", collection="sec_filings_bench_x")

    assert written > 0
    assert len(store.documents) == written


def test_an_unknown_release_writes_nothing(registry_root: Path) -> None:
    """test-plan §6 Release index builder (failure path: no such release, no write)."""
    store = RecordingStore()

    with pytest.raises(ValueError, match="alpha-evidence:9.9.9"):
        _module().build_release_index(
            "alpha-evidence:9.9.9",
            store,
            index_text="chunk",
            registry_root=registry_root,
            collection=BENCH_COLLECTION,
        )

    assert store.documents == []


@pytest.fixture
def unreachable_backend(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Settings that point every store at a refusing address, so a `main` that got as far as a
    store would fail with a connection error, not with the usage or refusal asserted below."""
    isolate_environment(monkeypatch, tmp_path, {"OPENSEARCH_URL": "http://127.0.0.1:1"})


@pytest.mark.parametrize("index_text", ["chunk", "header_v1"])
@pytest.mark.parametrize("collection", NOT_BENCH_COLLECTIONS, ids=NOT_BENCH_IDS)
def test_the_command_line_refuses_a_non_bench_collection_before_any_store_is_read(
    unreachable_backend: None,
    capsys: pytest.CaptureFixture[str],
    index_text: str,
    collection: str,
) -> None:
    """test-plan §6 Release index builder: a name that does not start `sec_filings_bench_` is
    refused before any write; the CLI takes `--release`, `--collection` and `--index-text`."""
    argv = ["--release", RELEASE_ID, "--collection", collection, "--index-text", index_text]

    with pytest.raises((SystemExit, ValueError)) as stopped:
        _module().main(argv)

    captured = capsys.readouterr()
    assert collection in f"{stopped.value} {captured.err}"
    assert getattr(stopped.value, "code", 1) not in (0, None)


@pytest.mark.parametrize(
    "argv",
    [
        ["--release", RELEASE_ID, "--collection", BENCH_COLLECTION, "--index-text", "bogus"],
        ["--collection", BENCH_COLLECTION, "--index-text", "chunk"],
        ["--release", RELEASE_ID, "--index-text", "chunk"],
        ["--release", RELEASE_ID, "--collection", BENCH_COLLECTION],
    ],
    ids=["unknown index text", "no release", "no collection", "no index text"],
)
def test_the_command_line_is_a_usage_error_without_all_three_options(
    unreachable_backend: None, argv: list[str]
) -> None:
    """test-plan §6 Release index builder: `--release`, `--collection` and `--index-text`
    (`chunk` or `header_v1`) are all required; nothing runs without them."""
    with pytest.raises(SystemExit) as stopped:
        _module().main(argv)

    assert stopped.value.code == 2
