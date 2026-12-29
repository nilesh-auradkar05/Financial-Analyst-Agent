"""A dense store with a fixed similarity per chunk, for the section-floor tests (test-plan §25).

`FakeRetrievalStore` numbers its scores by position inside each filtered result, so a section's
best chunk would score the same as the filing's best. The floor compares a missing section's best
chunk with the pool by dense score, so this store scores each chunk once, whatever the filters:
`search` honours ticker, filing type and section filters, orders by score (equal scores in
insertion order, as a store with no tie rule would) and returns at most `n_results`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from app.components.retrieval.vector_store import RetrievedChunk, SearchFilters, SearchResult
from tests.unit.trace_support import QUERY_WORDS

CANONICAL_SECTIONS = ("business", "risk_factors", "md&a", "market_risk")


@dataclass(frozen=True)
class Row:
    chunk_id: str
    section: str
    score: float
    ticker: str = "AAPL"
    filing_type: str = "10-K"


def text_of(chunk_id: str) -> str:
    """Text that holds a chunk-dependent share of the query words, so rerank order differs from
    dense order and the documents of a rerank request identify the chunks."""
    return f"note {chunk_id} " + " ".join(QUERY_WORDS[: sum(map(ord, chunk_id)) % 5])


class ScoredStore:
    def __init__(self, rows: list[Row]) -> None:
        self.rows = list(rows)

    def _chunk(self, row: Row) -> RetrievedChunk:
        return RetrievedChunk(
            id=row.chunk_id,
            text=text_of(row.chunk_id),
            metadata={
                "ticker": row.ticker,
                "filing_type": row.filing_type,
                "section_key": row.section,
            },
            distance=1 / row.score - 1,
        )

    def chunk(self, chunk_id: str) -> RetrievedChunk:
        return next(self._chunk(row) for row in self.rows if row.chunk_id == chunk_id)

    def search(
        self, query: str, filters: Optional[SearchFilters] = None, n_results: int = 5
    ) -> SearchResult:
        wanted: dict[str, Any] = {}
        if filters is not None:
            wanted = {
                "ticker": filters.ticker,
                "filing_type": filters.filing_type,
                "section": filters.section_key,
            }
        matching = [
            row
            for row in self.rows
            if all(value is None or getattr(row, name) == value for name, value in wanted.items())
        ]
        ranked = sorted(matching, key=lambda row: -row.score)[:n_results]
        chunks = [self._chunk(row) for row in ranked]
        return SearchResult(query=query, chunks=chunks, total_results=len(chunks))

    def search_by_ticker(
        self, query: str, ticker: str, n_results: int = 5, section: Optional[str] = None
    ) -> SearchResult:
        return self.search(
            query, SearchFilters(ticker=ticker, section_key=section), n_results=n_results
        )

    def dense_order(self, ticker: str = "AAPL", filing_type: str = "10-K") -> list[str]:
        """Every chunk of the filing, best first, as the store ranks them."""
        found = self.search(
            "", SearchFilters(ticker=ticker, filing_type=filing_type), n_results=len(self.rows)
        )
        return [chunk.id for chunk in found.chunks]
