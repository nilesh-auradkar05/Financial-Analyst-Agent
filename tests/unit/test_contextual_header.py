"""Trace: docs/test-plan.md §3 "Contextual header (FR.2, U; retrieval-benchmark §7f)".

`build_index_documents(filing, index_text="header_v1")` gives every chunk an `embedding_text`
(header, a blank line, the chunk text) and leaves ids, text and the rest of the metadata as the
`chunk` build has them. Every expected header is computed here from the filing the test builds.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pytest

import app.components.retrieval.ingestion as ingestion
from app.components.retrieval.vector_store import IndexDocument
from app.services.tools.sec_filings_tool import Filing, FilingMetaData, FilingSection

ACCESSION = "0000320193-25-000079"
FETCHED_AT = datetime(2026, 12, 29, 9, 30, tzinfo=timezone.utc)

# (section key, name the parser emits for it, item title the header carries)
SECTIONS = [
    ("business", "Item 1. Business", "Item 1. Business"),
    ("risk_factors", "Item 1A. Risk Factors", "Item 1A. Risk Factors"),
    (
        "md&a",
        "Item 7. Management's Discussion and Analysis",
        "Item 7. Management's Discussion and Analysis of Financial Condition and Results of "
        "Operations",
    ),
    (
        "market_risk",
        "Item 7A Quantitative and Qualitative Disclosures About Market Risk",
        "Item 7A. Quantitative and Qualitative Disclosures About Market Risk",
    ),
]
ITEM_TITLE = {key: title for key, _, title in SECTIONS}


def _filing(
    *,
    company_name: str | None = "Apple Inc.",
    report_date: str | None = "2025-09-27",
    filing_type: str = "10-K",
) -> Filing:
    return Filing(
        metadata=FilingMetaData(
            cik="0000320193",
            accession_number=ACCESSION,
            filing_type=filing_type,
            filing_date="2025-10-31",
            report_date=report_date,
            primary_document="aapl-20250927.htm",
            company_name=company_name,
            ticker="AAPL",
        ),
        sections={
            name: FilingSection(
                name=name,
                content=" ".join(f"{key}-sentence-{n} about the business." for n in range(260)),
            )
            for key, name, _ in SECTIONS
        },
    )


def _build(filing: Filing, **kwargs: Any) -> Any:
    return ingestion.build_index_documents(filing, fetched_at=FETCHED_AT, **kwargs)


def _header(company: str, form: str, report_date: str | None, section_key: str) -> str:
    title = ITEM_TITLE[section_key]
    if report_date is None:
        return f"{company} {form}. {title}."
    return f"{company} {form} for the fiscal year ended {report_date}. {title}."


@pytest.mark.parametrize("section_key", [key for key, _, _ in SECTIONS])
@pytest.mark.parametrize(
    ("company_name", "report_date", "company", "date"),
    [
        ("Apple Inc.", "2025-09-27", "Apple Inc.", "2025-09-27"),
        ("Apple Inc.", None, "Apple Inc.", None),
        (None, "2025-09-27", "AAPL", "2025-09-27"),
        (None, None, "AAPL", None),
    ],
    ids=["company+date", "company only", "date only (ticker)", "neither (ticker)"],
)
def test_header_v1_embedding_text_is_header_blank_line_and_the_chunk_text(
    section_key: str,
    company_name: str | None,
    report_date: str | None,
    company: str,
    date: str | None,
) -> None:
    """test-plan §3 Contextual header: header format, company else ticker, report_date absent,
    the four item titles."""
    result = _build(
        _filing(company_name=company_name, report_date=report_date), index_text="header_v1"
    )

    documents = [doc for doc in result.documents if doc.metadata["section_key"] == section_key]
    assert len(documents) > 1
    header = _header(company, "10-K", date, section_key)
    for document in documents:
        assert document.embedding_text == f"{header}\n\n{document.text}"


def test_header_v1_names_the_form_as_stored_in_the_metadata() -> None:
    """test-plan §3 Contextual header: `{form}` is the filing type (stored upper-case)."""
    result = _build(_filing(filing_type="10-k"), index_text="header_v1")

    business = next(doc for doc in result.documents if doc.metadata["section_key"] == "business")
    assert business.metadata["filing_type"] == "10-K"
    assert business.embedding_text == (
        f"{_header('Apple Inc.', '10-K', '2025-09-27', 'business')}\n\n{business.text}"
    )


def test_header_v1_changes_nothing_but_the_embedding_text_and_the_index_text_key() -> None:
    """test-plan §3 Contextual header: document ids, text and metadata equal those of
    `index_text="chunk"` apart from metadata `index_text` = `header_v1`."""
    filing = _filing()
    plain = _build(filing, index_text="chunk")
    contextual = _build(filing, index_text="header_v1")

    assert [doc.id for doc in contextual.documents] == [doc.id for doc in plain.documents]
    assert [doc.text for doc in contextual.documents] == [doc.text for doc in plain.documents]
    assert len(contextual.documents) > len(SECTIONS)
    for before, after in zip(plain.documents, contextual.documents, strict=True):
        assert after.metadata["index_text"] == "header_v1"
        assert {k: v for k, v in after.metadata.items() if k != "index_text"} == before.metadata
    assert contextual.sections_found == plain.sections_found
    assert contextual.sections_skipped == plain.sections_skipped


@pytest.mark.parametrize("explicit", [False, True], ids=["default", "explicit chunk"])
def test_chunk_text_leaves_the_live_ingestion_output_unchanged(explicit: bool) -> None:
    """test-plan §3 Contextual header: the default `index_text="chunk"` gives `embedding_text`
    None and no `index_text` key."""
    result = _build(_filing(), **({"index_text": "chunk"} if explicit else {}))

    assert result.documents
    for document in result.documents:
        assert document.embedding_text is None
        assert "index_text" not in document.metadata


def test_index_document_embedding_text_defaults_to_none() -> None:
    """test-plan §3 Contextual header: `IndexDocument.embedding_text` is optional, after
    `metadata`, and None unless given."""
    assert IndexDocument(id="a", text="t", metadata={"k": 1}).embedding_text is None
    given = IndexDocument(id="a", text="t", metadata={}, embedding_text="head\n\nt")
    assert (given.text, given.embedding_text) == ("t", "head\n\nt")


class RecordingStore:
    """Stands in for the vector store: keeps what `add_documents` receives."""

    def __init__(self) -> None:
        self.documents: list[IndexDocument] = []

    def add_documents(self, documents: list[IndexDocument]) -> int:
        self.documents.extend(documents)
        return len(documents)

    def delete_by_ticker(self, ticker: str) -> int:
        kept = [doc for doc in self.documents if doc.metadata.get("ticker") != ticker.upper()]
        deleted = len(self.documents) - len(kept)
        self.documents = kept
        return deleted

    def count_documents(self, filters: Any = None) -> int:
        return len(self.documents)


@pytest.mark.parametrize("replace_existing", [True, False], ids=["replace", "keep"])
def test_live_ingestion_writes_header_v1_documents(
    monkeypatch: pytest.MonkeyPatch, replace_existing: bool
) -> None:
    """test-plan §3 Live ingestion embeds the header: every document `ingest_filing` writes has
    `embedding_text` = header + blank line + text and metadata `index_text` = `header_v1`; ids
    and texts equal those of `build_index_documents(filing, index_text="chunk")`."""
    store = RecordingStore()
    monkeypatch.setattr(ingestion, "get_vector_store", lambda: store)
    filing = _filing()
    expected = _build(filing, index_text="chunk")

    result = ingestion.ingest_filing(filing, replace_existing=replace_existing)

    assert result.success is True
    assert len(expected.documents) > len(SECTIONS)
    assert result.documents_written == len(store.documents) == len(expected.documents)
    assert [doc.id for doc in store.documents] == [doc.id for doc in expected.documents]
    assert [doc.text for doc in store.documents] == [doc.text for doc in expected.documents]
    for document in store.documents:
        header = _header("Apple Inc.", "10-K", "2025-09-27", document.metadata["section_key"])
        assert document.embedding_text == f"{header}\n\n{document.text}"
        assert document.metadata["index_text"] == "header_v1"
