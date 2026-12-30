"""
Document Ingestion Module

This module handles the ingeestion of SEC filings into the vector store.

Ingestion Pipeline:
    1. Load filing (from disk or Download from EDGAR)
    2. Extract sections
    3. Chunk sections into smaller chunks
    4. Generate embeddings
    5. Store in ChromDB with metadata

Usage:
    from app.components.retrieval.ingestion import ingest_filing, ingest_10k_for_ticker

    # Ingest a filing object
    from app.services.tools.sec_filings_tool import download_10k
    filing = await download_10k("AAPL")
    count = ingest_filing(filing)

    # Or ingest directly by ticker
    count = await ingest_10k_for_ticker("AAPL")
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langsmith import get_current_run_tree
from loguru import logger

from app.cache import filing_results
from app.components.retrieval.embeddings import LIVE_INDEX_TEXT, estimate_tokens
from app.components.retrieval.sections import (
    DEFAULT_SECTIONS,
    SECTION_ITEM_TITLES,
    CanonicalSection,
    canonicalize_section_name,
    fallback_section,
)
from app.components.retrieval.vector_store import (
    IndexDocument,
    RetrievalStore,
    SearchFilters,
    get_vector_store,
)
from app.config import settings
from app.observability.langsmith import app_traceable, mark_trace_failed
from app.services.tools.sec_filings_tool import Filing, get_latest_10k

# Data Models


@dataclass(slots=True)
class BuildDocumentsResult:
    documents: list[IndexDocument]
    sections_requested: list[str] = field(default_factory=list)
    sections_found: list[str] = field(default_factory=list)
    sections_skipped: list[str] = field(default_factory=list)
    section_caps: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class IngestionResult:
    """
    Result of ingestion operation.

    Attributes:
        ticker: Stock ticker
        filing_type: Type of filing (10-K, 10-Q)
        filing_date: Date of filing
        total_chunks: Number of chunks created
        sections_processed: List of section names processed
        total_characters: Total characters processed
        error: Error message if ingestion failed
    """

    ticker: str
    filing_type: str
    filing_date: Optional[str] = None
    total_chunks: int = 0
    sections_processed: list[str] = field(default_factory=list)
    error: Optional[str] = None
    error_code: Optional[str] = None
    sections_requested: list[str] = field(default_factory=list)
    sections_found: list[str] = field(default_factory=list)
    sections_skipped: list[str] = field(default_factory=list)
    documents_written: int = 0

    @property
    def success(self) -> bool:
        return self.error is None and self.total_chunks > 0


# Text Splitter

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", ", ", " ", ""],
    length_function=len,
)


def clean_section_text(text: str) -> str:
    cleaned = text.replace("\r\n", "\n")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    return cleaned.strip()


def _required_metadata(metadata: Any, field_name: str) -> str:
    value = getattr(metadata, field_name, None)
    if value is None or str(value).strip() == "":
        raise ValueError(f"filing metadata missing required field: {field_name}")
    return str(value).strip()


def _source_url(metadata: Any) -> str:
    source_url = getattr(metadata, "source_url", None)
    if source_url is not None and str(source_url).strip():
        return str(source_url).strip()

    filing_url = getattr(metadata, "filing_url", None)
    if filing_url is not None and str(filing_url).strip():
        return str(filing_url).strip()

    raise ValueError("filing metadata missing required field: source_url")


def _build_document_id(accession_number: str) -> str:
    return accession_number


def _build_chunk_id(accession_number: str, section_key: str, chunk_index: int) -> str:
    return f"{accession_number}_{section_key}_{chunk_index:03d}"


def _build_section_lookup(filing: Filing) -> dict[str, tuple[str, Any]]:
    lookup: dict[str, tuple[str, Any]] = {}

    for raw_name, section in filing.sections.items():
        canonical = canonicalize_section_name(raw_name)
        if canonical is None:
            continue
        lookup.setdefault(canonical.key, (raw_name, section))
    return lookup


def _contextual_header(
    *, company: str, form: str, report_date: str | None, descriptor: CanonicalSection
) -> str:
    title = SECTION_ITEM_TITLES.get(descriptor.key, descriptor.display_name)
    period = f" for the fiscal year ended {report_date}" if report_date else ""
    return f"{company} {form}{period}. {title}."


def build_index_documents(
    filing: Filing,
    sections: list[str] | None = None,
    *,
    fetched_at: datetime | None = None,
    index_text: Literal["chunk", "header_v1"] = "chunk",
) -> BuildDocumentsResult:
    """Chunk the requested sections of a filing into index documents.

    Args:
        filing: Parsed filing whose sections are chunked.
        sections: Section names to index (defaults to DEFAULT_SECTIONS).
        fetched_at: Fetch time stored per chunk as `fetched_at` (SPEC 7.y); default now (UTC).
        index_text: `header_v1` embeds each chunk behind a header naming company, form, period
            and item (retrieval-benchmark 7f); `chunk` embeds the chunk text alone.
    """
    stamp = fetched_at or datetime.now(timezone.utc)
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=timezone.utc)
    fetched_at_iso = stamp.isoformat()

    ticker = _required_metadata(filing.metadata, "ticker").upper()
    filing_type = _required_metadata(filing.metadata, "filing_type").upper()
    filing_date = _required_metadata(filing.metadata, "filing_date")
    company_name = getattr(filing.metadata, "company_name", None)
    report_date = getattr(filing.metadata, "report_date", None)
    accession_number = _required_metadata(filing.metadata, "accession_number")
    source_url = _source_url(filing.metadata)

    requested_section_names = sections or DEFAULT_SECTIONS
    requested_descriptors: list[CanonicalSection] = []

    for section_name in requested_section_names:
        requested_descriptors.append(
            canonicalize_section_name(section_name) or fallback_section(section_name)
        )

    requested_keys = [descriptor.key for descriptor in requested_descriptors]
    available_sections = _build_section_lookup(filing)
    document_id = _build_document_id(accession_number)

    documents: list[IndexDocument] = []
    sections_found: list[str] = []
    sections_skipped: list[str] = []
    section_caps: list[dict[str, Any]] = []
    cap_tokens = settings.embedding.input_token_limit * 95 // 100
    cap_chars = cap_tokens * 4

    for descriptor in requested_descriptors:
        resolved = available_sections.get(descriptor.key)
        if resolved is None:
            sections_skipped.append(descriptor.key)
            continue

        raw_section_name, section_obj = resolved
        raw_text = getattr(section_obj, "content", "") or ""
        cleaned_text = clean_section_text(raw_text)

        if not cleaned_text:
            sections_skipped.append(descriptor.key)
            continue

        kept_text = cleaned_text[:cap_chars]
        chunks = [chunk.strip() for chunk in text_splitter.split_text(kept_text) if chunk.strip()]
        if not chunks:
            sections_skipped.append(descriptor.key)
            continue

        sections_found.append(descriptor.key)
        cap = {
            "section_key": descriptor.key,
            "chars": len(cleaned_text),
            "estimated_tokens": estimate_tokens(cleaned_text),
            "cap_tokens": cap_tokens,
            "kept_chars": len(kept_text),
            "capped": len(kept_text) < len(cleaned_text),
        }
        section_caps.append(cap)
        logger.log(
            "WARNING" if cap["capped"] else "INFO",
            f"Section cap {ticker} {accession_number} {descriptor.key}: "
            f"chars={cap['chars']} estimated_tokens={cap['estimated_tokens']} "
            f"cap_tokens={cap_tokens} kept_chars={cap['kept_chars']} capped={cap['capped']}",
        )
        parent_section_id = f"{document_id}:{descriptor.key}"
        header = (
            _contextual_header(
                company=company_name or ticker,
                form=filing_type,
                report_date=report_date,
                descriptor=descriptor,
            )
            if index_text == "header_v1"
            else None
        )

        for chunk_idx, chunk_txt in enumerate(chunks):
            chunk_id = _build_chunk_id(accession_number, descriptor.key, chunk_idx)
            metadata = {
                "ticker": ticker,
                "company_name": company_name,
                "filing_type": filing_type,
                "filing_date": filing_date,
                "accession_number": accession_number,
                "source_url": source_url,
                "section": descriptor.display_name,
                "section_name": descriptor.display_name,
                "section_key": descriptor.key,
                "source_section_name": raw_section_name,
                "chunk_id": chunk_id,
                "chunk_index": chunk_idx,
                "parent_section_id": parent_section_id,
                "document_id": document_id,
                "fetched_at": fetched_at_iso,
                "index_text": index_text if header else None,
            }
            metadata = {k: v for k, v in metadata.items() if v is not None}
            documents.append(
                IndexDocument(
                    id=chunk_id,
                    text=chunk_txt,
                    metadata=metadata,
                    embedding_text=f"{header}\n\n{chunk_txt}" if header else None,
                )
            )

    return BuildDocumentsResult(
        documents=documents,
        sections_requested=requested_keys,
        sections_found=sections_found,
        sections_skipped=sections_skipped,
        section_caps=section_caps,
    )


def _count_existing_documents(store: RetrievalStore, ticker: str) -> int:
    return store.count_documents(SearchFilters(ticker=ticker))


def _write_documents(store: RetrievalStore, documents: list[IndexDocument]) -> int:
    if not documents:
        return 0

    return store.add_documents(documents)


# Ingestion functions


@app_traceable(name="ingest_filing", run_type="chain", tags=["rag", "ingestion"])
def ingest_filing(
    filing: Filing,
    sections: list[str] | None = None,
    replace_existing: bool = False,
) -> IngestionResult:
    """
    Ingest a filing into the vector store.

    Args:
        filing: Filing object with sections
        sections: Sections to process (defaults to DEFAULT_SECTIONS)
        replace_existing: Delete existing chunks for this ticker first

    Returns:
        IngestionResult with status
    """
    start = datetime.now(timezone.utc)

    ticker: str = (filing.metadata.ticker or "").upper()
    filing_type = filing.metadata.filing_type
    filing_date = getattr(filing.metadata, "filing_date", None)

    logger.info(f"Ingesting {filing_type} for {ticker}")

    store = get_vector_store()

    if not replace_existing:
        existing_count = _count_existing_documents(store, ticker)
        if existing_count:
            logger.info(f"Chunks already present for {ticker} ({existing_count})")
            return IngestionResult(
                ticker=ticker,
                filing_type=filing_type,
                filing_date=filing_date,
                total_chunks=existing_count,
                sections_processed=[],
                sections_requested=[],
                sections_found=[],
                sections_skipped=[],
                documents_written=0,
            )

    # Delete existing if requested
    if replace_existing:
        deleted = store.delete_by_ticker(ticker)
        if deleted:
            logger.info(f"Deleted {deleted} existing chunks")

    build_result = build_index_documents(
        filing=filing, sections=sections, index_text=LIVE_INDEX_TEXT
    )
    if run := get_current_run_tree():
        run.metadata.update(section_caps=build_result.section_caps)

    if not build_result.documents:
        return IngestionResult(
            ticker=ticker,
            filing_type=filing_type,
            filing_date=filing_date,
            error="No content found in requested sections",
            sections_requested=build_result.sections_requested,
            sections_found=build_result.sections_found,
            sections_skipped=build_result.sections_skipped,
            documents_written=0,
        )

    documents_written = _write_documents(store, build_result.documents)
    duration = datetime.now(timezone.utc) - start

    logger.info(
        "Ingested %s chunks across %s sections in %.1fs",
        documents_written,
        len(build_result.sections_found),
        duration.total_seconds(),
    )

    return IngestionResult(
        ticker=ticker,
        filing_type=filing_type,
        filing_date=filing_date,
        total_chunks=documents_written,
        sections_processed=build_result.sections_found,
        sections_requested=build_result.sections_requested,
        sections_found=build_result.sections_found,
        sections_skipped=build_result.sections_skipped,
        documents_written=documents_written,
    )


@app_traceable(name="ingest_10k_for_ticker", run_type="chain", tags=["rag", "10k"])
async def ingest_10k_for_ticker(
    ticker: str,
    sections: Optional[list[str]] = None,
    replace_existing: bool = False,
) -> IngestionResult:
    """
    Download and ingest the latest 10-K for a ticker.

    This is the main convenience function for indexing a company.

    Args:
        ticker: Stock ticker symbol
        sections: Sections to ingest (optional)

    Returns:
        IngestionResult

    Example:
        result = await ingest_10k_for_ticker("AAPL")
        print(f"Ingested {result.total_chunks} chunks")
    """
    logger.info(f"Starting 10-K ingestion for {ticker}")

    normalized_ticker = ticker.upper().strip()
    try:
        filing = await get_latest_10k(normalized_ticker)
        if filing is None:
            return IngestionResult(
                ticker=normalized_ticker,
                filing_type="10-K",
                error=f"No 10-K filings found for {normalized_ticker}.",
                error_code="filing_not_found",
            )
        # Embedding and store writes are blocking; keep them off the event loop.
        result = await asyncio.to_thread(
            ingest_filing,
            filing=filing,
            sections=sections,
            replace_existing=replace_existing,
        )
        if result.success:
            filing_results.FILING_CACHE.invalidate(normalized_ticker)
        return result
    except Exception:
        logger.error(f"Failed to ingest 10-K for {normalized_ticker}")
        mark_trace_failed("ingestion_failed")

        return IngestionResult(
            ticker=normalized_ticker,
            filing_type="10-K",
            error="10-K ingestion failed.",
        )
