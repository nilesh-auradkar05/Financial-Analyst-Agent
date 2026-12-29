"""FR.2: the OpenSearch store embeds a document's `embedding_text` (test-plan §25 "Store embeds the
embedding text (FR.2, C)").

Runs against the local OpenSearch test container. Vectors come from the 16-d hashed bag-of-words
fake embedder, so which chunk is nearest to a query is a function of the words each text holds;
the ranking expected below is computed from that same embedder.
"""

from __future__ import annotations

import math
from typing import Any

from app.components.retrieval.vector_store import IndexDocument, SearchFilters
from tests.rag.helpers import FakeEmbedder

QUERY = "zyxquantum"
HEADER_TEXT = f"Apple Inc. 10-K for the fiscal year ended 2025-09-27. {QUERY}."
FAR_TEXT = "Net sales increased during the fiscal year driven by higher services revenue"
NEAR_TEXT = f"{QUERY} exposure appears among several other filing words today"


def _document(
    chunk_id: str,
    text: str,
    *,
    ticker: str = "AAPL",
    embedding_text: str | None = None,
    **extra: Any,
) -> IndexDocument:
    metadata = {
        "ticker": ticker,
        "company_name": ticker,
        "filing_type": "10-K",
        "filing_date": "2025-10-31",
        "accession_number": f"{ticker}-10-K",
        "source_url": f"https://www.sec.gov/Archives/{ticker}",
        "section": "risk_factors",
        "section_name": "risk_factors",
        "section_key": "risk_factors",
        "chunk_id": chunk_id,
        "chunk_index": 0,
        **extra,
    }
    return IndexDocument(id=chunk_id, text=text, metadata=metadata, embedding_text=embedding_text)


def _corpus(*, contextual: bool) -> list[IndexDocument]:
    """`far` holds words unrelated to the query; with `contextual` its embedding text is the
    query's own word, so it is the nearest chunk. `near` is the nearest chunk without it."""
    return [
        _document(
            "far",
            FAR_TEXT,
            embedding_text=QUERY if contextual else None,
            **({"index_text": "header_v1"} if contextual else {}),
        ),
        _document("near", NEAR_TEXT),
        _document("other-ticker", FAR_TEXT, ticker="MSFT"),
    ]


def _cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=True)) / math.sqrt(
        sum(x * x for x in a) * sum(y * y for y in b)
    )


def _expected_order(embedder: FakeEmbedder, texts: dict[str, str]) -> list[str]:
    query = embedder.embed_query(QUERY)
    return sorted(texts, key=lambda cid: -_cosine(query, embedder.embed_documents([texts[cid]])[0]))


def test_search_ranks_by_the_embedded_text_and_returns_the_stored_chunk(
    make_store, embedder: FakeEmbedder
) -> None:
    """test-plan §25 Store embeds the embedding text (FR.2, C): `add_documents` embeds
    `embedding_text` when a document has one, else `text`; the returned text is `text`; metadata
    is stored as given; a search under the same filters returns the same chunk ids, texts and
    metadata as for documents without `embedding_text`, ranked by the embedded text."""
    filters = SearchFilters(ticker="AAPL", filing_type="10-K")
    plain_store, contextual_store = make_store(), make_store()
    plain_store.add_documents(_corpus(contextual=False))
    contextual_store.add_documents(_corpus(contextual=True))

    plain = plain_store.search(QUERY, filters=filters, n_results=5).chunks
    contextual = contextual_store.search(QUERY, filters=filters, n_results=5).chunks

    # Ranked by the embedded text, computed from the embedder: the header text puts `far` first.
    assert [c.id for c in plain] == _expected_order(embedder, {"far": FAR_TEXT, "near": NEAR_TEXT})
    assert [c.id for c in contextual] == _expected_order(
        embedder, {"far": QUERY, "near": NEAR_TEXT}
    )
    assert [c.id for c in plain] != [c.id for c in contextual]
    assert contextual[0].id == "far"

    # The same chunks, text and metadata come back (the filter still applies).
    assert {c.id for c in plain} == {c.id for c in contextual} == {"far", "near"}
    given = {doc.id: doc for doc in _corpus(contextual=True)}
    for chunk in contextual:
        assert chunk.text == given[chunk.id].text
        assert {k: chunk.metadata[k] for k in given[chunk.id].metadata} == given[chunk.id].metadata
    assert {c.id: c.text for c in plain} == {c.id: c.text for c in contextual}


def test_a_header_text_in_embedding_text_is_not_stored_as_chunk_text(make_store) -> None:
    """test-plan §25 Store embeds the embedding text (FR.2, C): the stored and returned chunk text
    is `text` either way (hybrid search reads the stored text too)."""
    store = make_store()
    store.add_documents(
        [
            _document("far", FAR_TEXT, embedding_text=HEADER_TEXT),
            _document("near", NEAR_TEXT),
        ]
    )

    dense = store.search(QUERY, n_results=5).chunks
    hybrid = store.search_hybrid(QUERY, n_results=5).chunks

    stored = {"far": FAR_TEXT, "near": NEAR_TEXT}
    assert {c.id: c.text for c in dense} == stored
    assert hybrid
    assert {c.id: c.text for c in hybrid}.items() <= stored.items()
    assert not any(HEADER_TEXT in c.text for c in dense + hybrid)
