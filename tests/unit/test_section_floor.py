"""Trace: docs/test-plan.md §25, "Section floor pool (FR.1, U; retrieval-benchmark §7e)" and
"Section-routed candidates (FR.1, U)"; §25 "Retrieval trace" (amended FR.1: `section_key`).

`search_reranked(..., candidates="dense_section_floor", candidate_pool=N)` starts from the store's
dense top N and, for each canonical section with no chunk in it, takes that section's best dense
chunk and drops the lowest-ranked chunk of the section holding the most chunks at that moment. The
pool goes to the reranker in one call. `search_reranked(..., section_key=S)` draws its candidates
from section S, or from the whole filing when S has no chunk for the ticker and filing type.

The floor runs over `ScoredStore` (tests/unit/section_floor_support.py): a dense store whose chunk
scores do not depend on the filters. Each scenario's expected pool is derived by hand from the
row's scores and noted in its docstring; the trace expectations are computed from the store's own
chunks and the loopback rerank fake's relevance function. The routed cases run over the shared
`FakeRetrievalStore`, with expectations computed from the same filtered store calls.
"""

from __future__ import annotations

from typing import Any

import pytest

from app.components.retrieval.vector_store import RetrievedChunk, SearchFilters
from tests.rerank_api import rerank_api
from tests.unit.fake_foundry import relevance
from tests.unit.fake_retrieval_store import FakeRetrievalStore, make_point
from tests.unit.section_floor_support import CANONICAL_SECTIONS, Row, ScoredStore
from tests.unit.trace_support import (
    QUERY,
    QUERY_WORDS,
    assert_trace_equals,
    expected_trace,
    expected_trace_of,
)

BIZ, RISK, MDA, MKT = CANONICAL_SECTIONS
TOP_K = 3


def _floor(store: ScoredStore, pool: int, **overrides: Any) -> Any:
    arguments: dict[str, Any] = {
        "query": QUERY,
        "ticker": "AAPL",
        "filing_type": "10-K",
        "top_k": TOP_K,
        "candidates": "dense_section_floor",
        "candidate_pool": pool,
    }
    return rerank_api.search_reranked(store, **{**arguments, **overrides})


def _pool_ids(result: Any) -> list[str]:
    return [candidate.chunk_id for candidate in result.trace.candidates]


def _assert_floor_result(
    store: ScoredStore, foundry_rerank: Any, result: Any, pool: int, expected: list[str]
) -> None:
    """Everything the row fixes about the outcome of a floor search whose pool is `expected`."""
    trace = result.trace
    chunks = [store.chunk(chunk_id) for chunk_id in expected]
    assert [c.chunk_id for c in trace.candidates] == expected
    assert len(set(expected)) == len(expected), "no chunk is in the pool twice"
    assert len(expected) <= pool
    assert trace.candidate_source == "dense_section_floor"
    assert trace.candidate_pool == pool
    assert trace.section_key is None
    assert [c.dense_rank for c in trace.candidates] == list(range(1, len(expected) + 1))
    assert_trace_equals(
        trace.model_dump(),
        expected_trace_of(
            chunks,
            QUERY,
            relevance,
            ticker="AAPL",
            filing_type="10-K",
            source="dense_section_floor",
            pool=pool,
            top_k=TOP_K,
        ),
    )
    ranked = sorted(chunks, key=lambda chunk: -relevance(QUERY, chunk.text))
    assert [chunk.id for chunk in result.chunks] == [chunk.id for chunk in ranked[:TOP_K]]
    for chunk in result.chunks:
        assert chunk.metadata["candidate_rank"] == expected.index(chunk.id) + 1
    requests = foundry_rerank.requests
    assert len(requests) == 1, "one rerank call"
    assert requests[0].body["query"] == QUERY
    assert requests[0].body["documents"] == [chunk.text for chunk in chunks]
    dense = store.dense_order()
    for section in CANONICAL_SECTIONS:
        in_section = [chunk_id for chunk_id in expected if store.chunk(chunk_id).section == section]
        assert in_section == [c for c in dense if c in in_section], (
            "chunks of one section keep their relative dense order"
        )


def _filing(*rows: tuple[str, str, float], distractors: bool = True) -> ScoredStore:
    """AAPL 10-K rows (id, section, score); with `distractors`, a `market_risk` chunk of another
    company and one of an AAPL 10-Q that outscore everything, which no search under the ticker and
    filing-type filters may use."""
    built = [Row(chunk_id, section, score) for chunk_id, section, score in rows]
    if distractors:
        built.append(Row("msft-market", MKT, 0.99, ticker="MSFT"))
        built.append(Row("aapl-10q-market", MKT, 0.98, filing_type="10-Q"))
    return ScoredStore(built)


# ---- one section missing -----------------------------------------------------------------


def test_one_missing_section_is_filled_by_its_best_chunk_and_costs_the_biggest_section_its_last(
    foundry_rerank: Any,
) -> None:
    """test-plan §25: Section floor pool (a missing section's best dense chunk, under the ticker and
    filing-type filters, replaces the lowest-ranked chunk of the section with the most chunks).

    Top 6 = b1 .95, r1 .90, b2 .85, m1 .80, b3 .75, r2 .70: business holds 3, risk 2, md&a 1, so
    b3 goes. `market_risk` has k1 .50 and k2 .40 outside the pool: k1 enters. Dropping the pool's
    lowest chunk (r2) or taking k2 would fail; so would taking the other company's or the 10-Q's
    `market_risk` chunk."""
    store = _filing(
        ("b1", BIZ, 0.95),
        ("r1", RISK, 0.90),
        ("b2", BIZ, 0.85),
        ("m1", MDA, 0.80),
        ("b3", BIZ, 0.75),
        ("r2", RISK, 0.70),
        ("b4", BIZ, 0.60),
        ("k1", MKT, 0.50),
        ("k2", MKT, 0.40),
    )

    result = _floor(store, 6)

    _assert_floor_result(store, foundry_rerank, result, 6, ["b1", "r1", "b2", "m1", "r2", "k1"])


# ---- two missing sections: the count is taken again after each addition -------------------


def test_each_addition_counts_the_pool_again_and_a_tie_goes_to_the_lower_ranked_lowest_chunk(
    foundry_rerank: Any,
) -> None:
    """test-plan §25: Section floor pool (each addition removes the lowest-ranked chunk of the
    section with the most chunks in the pool at that moment; ties: the section whose lowest chunk
    ranks lower).

    Top 6 alternate business / risk (b1 r1 b2 r2 b3 r3): 3 each, tie, risk's lowest (rank 6) ranks
    lower, so r3 goes; then business holds 3 against 2, so b3 goes. `md&a` (m1 .60) and
    `market_risk` (k1 .50) enter. Counting once would drop r3 and r2."""
    store = _filing(
        ("b1", BIZ, 0.95),
        ("r1", RISK, 0.90),
        ("b2", BIZ, 0.85),
        ("r2", RISK, 0.80),
        ("b3", BIZ, 0.75),
        ("r3", RISK, 0.70),
        ("m1", MDA, 0.60),
        ("m2", MDA, 0.30),
        ("k1", MKT, 0.50),
        ("k2", MKT, 0.20),
    )

    result = _floor(store, 6)

    _assert_floor_result(store, foundry_rerank, result, 6, ["b1", "r1", "b2", "r2", "m1", "k1"])


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        pytest.param(
            [
                ("b1", BIZ, 0.95),
                ("b2", BIZ, 0.90),
                ("b3", BIZ, 0.85),
                ("m1", MDA, 0.80),
                ("m2", MDA, 0.75),
            ],
            ["b1", "b2", "m1", "r1", "k1"],
            id="after-business-drops-md&a-lowest-ranks-lower",
        ),
        pytest.param(
            [
                ("b1", BIZ, 0.95),
                ("m1", MDA, 0.90),
                ("m2", MDA, 0.88),
                ("b2", BIZ, 0.80),
                ("b3", BIZ, 0.70),
            ],
            ["b1", "m1", "m2", "r1", "k1"],
            id="after-business-drops-business-lowest-ranks-lower",
        ),
    ],
)
def test_the_second_addition_removes_from_the_section_the_first_one_left_tied(
    rows: list[tuple[str, str, float]], expected: list[str], foundry_rerank: Any
) -> None:
    """test-plan §25: Section floor pool (two missing sections; removal at that moment; ties: the
    section whose lowest chunk ranks lower).

    Business holds 3 against md&a's 2, so b3 goes first; the second addition meets a 2-2 tie and
    drops the lowest chunk of the section whose lowest chunk ranks lower (m2 in the first variant,
    b2 in the second). Dropping the two lowest-ranked chunks of the pool would fail both."""
    store = _filing(
        *rows, ("r1", RISK, 0.60), ("r2", RISK, 0.20), ("k1", MKT, 0.50), ("k2", MKT, 0.10)
    )

    result = _floor(store, 5)

    _assert_floor_result(store, foundry_rerank, result, 5, expected)


# ---- ties between the sections holding the most chunks ------------------------------------


@pytest.mark.parametrize(
    ("rows", "dropped"),
    [
        pytest.param(
            [("r1", RISK, 0.95), ("m1", MDA, 0.90), ("b1", BIZ, 0.85), ("r2", RISK, 0.80),
             ("m2", MDA, 0.75), ("b2", BIZ, 0.55)],
            "b2",
            id="business-holds-the-lowest",
        ),
        pytest.param(
            [("b1", BIZ, 0.95), ("m1", MDA, 0.90), ("r1", RISK, 0.85), ("b2", BIZ, 0.80),
             ("m2", MDA, 0.75), ("r2", RISK, 0.55)],
            "r2",
            id="risk-holds-the-lowest",
        ),
        pytest.param(
            [("b1", BIZ, 0.95), ("r1", RISK, 0.90), ("m1", MDA, 0.85), ("b2", BIZ, 0.80),
             ("r2", RISK, 0.75), ("m2", MDA, 0.55)],
            "m2",
            id="md&a-holds-the-lowest",
        ),
    ],
)  # fmt: skip
def test_sections_tied_for_most_chunks_lose_the_one_whose_lowest_chunk_ranks_lower(
    rows: list[tuple[str, str, float]], dropped: str, foundry_rerank: Any
) -> None:
    """test-plan §25: Section floor pool (ties: the section whose lowest chunk ranks lower).

    Business, risk and md&a hold 2 each in the top 6 and `market_risk` (k1 .50) is missing; the
    chunk that goes is the lowest-ranked of the section holding the pool's lowest chunk, whichever
    section that is (so a fixed section order would fail two of the three variants)."""
    store = _filing(*rows, ("k1", MKT, 0.50), ("k2", MKT, 0.40))

    result = _floor(store, 6)

    expected = [chunk_id for chunk_id, _section, _score in rows if chunk_id != dropped] + ["k1"]
    _assert_floor_result(store, foundry_rerank, result, 6, expected)


# ---- sections that add nothing ------------------------------------------------------------


def test_a_section_with_no_chunk_in_the_filing_adds_nothing(foundry_rerank: Any) -> None:
    """test-plan §25: Section floor pool (a section with no chunk adds nothing): `market_risk`
    exists only for another company and for a 10-Q, so the pool is the dense top 5, same as
    `dense`."""
    store = _filing(
        ("b1", BIZ, 0.95),
        ("r1", RISK, 0.90),
        ("b2", BIZ, 0.85),
        ("m1", MDA, 0.80),
        ("b3", BIZ, 0.75),
        ("b4", BIZ, 0.50),
        ("r2", RISK, 0.40),
    )

    result = _floor(store, 5)

    _assert_floor_result(store, foundry_rerank, result, 5, ["b1", "r1", "b2", "m1", "b3"])
    assert set(_pool_ids(result)).isdisjoint({"msft-market", "aapl-10q-market"})


def test_with_two_sections_missing_and_one_absent_only_the_present_one_is_added(
    foundry_rerank: Any,
) -> None:
    """test-plan §25: Section floor pool (a section with no chunk adds nothing; each addition
    removes one chunk): risk (r1 .60) is missing and has a chunk, `market_risk` is missing and has
    none for this filing, so exactly one chunk goes (b3, from business's 3 against md&a's 2)."""
    store = _filing(
        ("b1", BIZ, 0.95),
        ("b2", BIZ, 0.90),
        ("b3", BIZ, 0.85),
        ("m1", MDA, 0.80),
        ("m2", MDA, 0.75),
        ("r1", RISK, 0.60),
        ("b4", BIZ, 0.50),
    )

    result = _floor(store, 5)

    _assert_floor_result(store, foundry_rerank, result, 5, ["b1", "b2", "m1", "m2", "r1"])


def test_a_filing_smaller_than_the_pool_is_returned_whole(foundry_rerank: Any) -> None:
    """test-plan §25: Section floor pool (the pool is at most N; a section with no chunk adds
    nothing): a filing of four chunks in two sections and N = 15 gives a pool of those four,
    ordered by dense score; the trace still records the pool requested."""
    store = _filing(("r1", RISK, 0.70), ("b1", BIZ, 0.90), ("b2", BIZ, 0.80), ("r2", RISK, 0.60))

    result = _floor(store, 15)

    _assert_floor_result(store, foundry_rerank, result, 15, ["b1", "b2", "r1", "r2"])
    assert len(result.trace.candidates) == 4


# ---- all four sections present -------------------------------------------------------------


def test_with_all_four_sections_in_the_dense_pool_the_floor_changes_nothing(
    foundry_rerank: Any,
) -> None:
    """test-plan §25: Section floor pool (all four sections present -> the same pool, result and
    trace candidates as `candidates="dense"`)."""
    store = _filing(
        ("b1", BIZ, 0.95),
        ("r1", RISK, 0.90),
        ("m1", MDA, 0.85),
        ("k1", MKT, 0.80),
        ("b2", BIZ, 0.75),
        ("r2", RISK, 0.70),
        ("b3", BIZ, 0.60),
        ("k2", MKT, 0.50),
    )

    floored = _floor(store, 6)
    dense = _floor(store, 6, candidates="dense")

    assert _pool_ids(floored) == _pool_ids(dense) == ["b1", "r1", "m1", "k1", "b2", "r2"]
    assert [c.model_dump() for c in floored.trace.candidates] == [
        c.model_dump() for c in dense.trace.candidates
    ]
    assert [c.id for c in floored.chunks] == [c.id for c in dense.chunks]
    assert floored.trace.candidate_source == "dense_section_floor"
    assert dense.trace.candidate_source == "dense"
    assert floored.trace.kept_dense_ranks == dense.trace.kept_dense_ranks
    assert floored.trace.pool_sections == dense.trace.pool_sections


# ---- ordering of the final pool ------------------------------------------------------------


def test_the_final_pool_is_ordered_by_dense_score_then_chunk_id(foundry_rerank: Any) -> None:
    """test-plan §25: Section floor pool (the pool is ordered by dense score, ties: chunk id; trace
    candidates are the final pool in that order, `dense_rank` = position in it).

    The store returns equal scores in insertion order: z-r1 before a-b1 at .90, z-m1 before the
    added a-k1 at .70. Business holds 3 so y-b3 goes; `market_risk` enters as a-k1. Sorted by
    (score desc, id): a-b1, z-r1, b-b2, a-k1, z-m1."""
    store = _filing(
        ("z-r1", RISK, 0.90),
        ("a-b1", BIZ, 0.90),
        ("b-b2", BIZ, 0.85),
        ("y-b3", BIZ, 0.80),
        ("z-m1", MDA, 0.70),
        ("a-k1", MKT, 0.70),
    )
    assert store.dense_order()[:5] == ["z-r1", "a-b1", "b-b2", "y-b3", "z-m1"], "precondition"

    result = _floor(store, 5)

    expected = ["a-b1", "z-r1", "b-b2", "a-k1", "z-m1"]
    trace = result.trace
    assert [c.chunk_id for c in trace.candidates] == expected
    assert [c.dense_rank for c in trace.candidates] == [1, 2, 3, 4, 5]
    assert [c.dense_score for c in trace.candidates] == pytest.approx(
        [store.chunk(chunk_id).relevance_score for chunk_id in expected]
    )
    assert foundry_rerank.requests[0].body["documents"] == [
        store.chunk(chunk_id).text for chunk_id in expected
    ]


# ---- trace --------------------------------------------------------------------------------


def test_the_floor_trace_derives_its_gap_and_sections_from_the_final_pool(
    foundry_rerank: Any,
) -> None:
    """test-plan §25: Section floor pool (trace candidates = the final pool; `candidate_source` =
    `dense_section_floor`) and Retrieval trace (derived `dense_score_gap`, `pool_sections`,
    `kept_dense_ranks` over the pool the reranker saw): the gap runs from rank 1 to the added chunk
    at the pool's end, and the dropped chunk is in no count."""
    store = _filing(
        ("b1", BIZ, 0.95),
        ("r1", RISK, 0.90),
        ("b2", BIZ, 0.85),
        ("m1", MDA, 0.80),
        ("b3", BIZ, 0.75),
        ("r2", RISK, 0.70),
        ("k1", MKT, 0.50),
    )

    result = _floor(store, 6)

    trace = result.trace
    assert trace.dense_score_gap == pytest.approx(
        store.chunk("b1").relevance_score - store.chunk("k1").relevance_score
    )
    assert trace.pool_sections == {BIZ: 2, RISK: 2, MDA: 1, MKT: 1}
    assert sum(trace.pool_sections.values()) == 6
    assert trace.kept_dense_ranks == [
        [c.chunk_id for c in trace.candidates].index(chunk.id) + 1 for chunk in result.chunks
    ]


@pytest.mark.parametrize("ticker", ["AAPL", "NVDA"])
def test_a_store_with_no_candidates_gives_an_empty_result_and_no_rerank_request(
    foundry_rerank: Any, ticker: str
) -> None:
    """test-plan §25: Section floor pool (no candidates -> empty result and no rerank request): an
    empty store and a store with chunks of other companies only."""
    store = ScoredStore([] if ticker == "AAPL" else [Row("a1", BIZ, 0.9)])

    result = _floor(store, 6, ticker=ticker)

    assert result.chunks == []
    assert isinstance(result.trace, rerank_api.RetrievalTrace)
    assert result.trace.candidates == []
    assert result.trace.candidate_source == "dense_section_floor"
    assert result.trace.dense_score_gap is None
    assert foundry_rerank.requests == []


def test_the_trace_models_accept_the_floor_source_and_a_section() -> None:
    """test-plan §25: Retrieval trace (amended FR.1: `section_key` records the section filter;
    `candidate_source` may be `dense_section_floor`)."""
    fields = {
        "query": QUERY,
        "ticker": "AAPL",
        "filing_type": "10-K",
        "candidate_pool": 15,
        "candidates": [],
        "kept_dense_ranks": [],
    }

    floor = rerank_api.RetrievalTrace(
        **fields, candidate_source="dense_section_floor", section_key=None
    )
    routed = rerank_api.RetrievalTrace(**fields, candidate_source="dense", section_key=BIZ)

    assert floor.candidate_source == "dense_section_floor"
    assert floor.model_dump()["section_key"] is None
    assert routed.model_dump()["section_key"] == BIZ


# ---- section-routed candidates -------------------------------------------------------------

ROUTED_POOL = 10


def _routed_store() -> FakeRetrievalStore:
    """AAPL 10-K: thirty `business` chunks in dense order first, then five `risk_factors` and three
    `md&a`; ahead of all of them, `risk_factors` chunks of MSFT and of an AAPL 10-Q, which no AAPL
    10-K search may return. Every `risk_factors` chunk lies beyond the whole-filing top 10."""

    def text(number: int) -> str:
        return f"note {number} " + " ".join(QUERY_WORDS[: number % 5])

    points = [
        make_point("msft-risk-0", text(90), RISK, ticker="MSFT"),
        make_point("aapl-10q-risk-0", text(91), RISK, filing_type="10-Q"),
    ]
    points += [make_point(f"biz-{n:02d}", text(n), BIZ) for n in range(30)]
    points += [make_point(f"risk-{n}", text(40 + n), RISK) for n in range(5)]
    points += [make_point(f"mda-{n}", text(50 + n), MDA) for n in range(3)]
    return FakeRetrievalStore(points)


def _routed(store: FakeRetrievalStore, **overrides: Any) -> Any:
    arguments: dict[str, Any] = {
        "query": QUERY,
        "ticker": "AAPL",
        "filing_type": "10-K",
        "top_k": TOP_K,
        "candidates": "dense",
        "candidate_pool": ROUTED_POOL,
    }
    return rerank_api.search_reranked(store, **{**arguments, **overrides})


def _routed_expectation(store: FakeRetrievalStore, source: str, section: str | None) -> dict:
    return expected_trace(
        store,
        QUERY,
        relevance,
        ticker="AAPL",
        filing_type="10-K",
        source=source,
        pool=ROUTED_POOL,
        top_k=TOP_K,
        section_key=section,
    )


@pytest.mark.parametrize("source", ["dense", "hybrid"])
@pytest.mark.parametrize(("section", "count"), [(RISK, 5), (MDA, 3), (BIZ, 30)])
def test_a_routed_search_draws_every_candidate_from_its_section(
    foundry_rerank: Any, source: str, section: str, count: int
) -> None:
    """test-plan §25: Section-routed candidates (candidates come from the store's search under the
    ticker, filing-type and `section_key` filters, so every candidate is from section S; the trace
    records S): the section's chunks lie beyond the whole-filing top 10, so filtering that pool
    afterwards would find none; other companies' and the 10-Q's chunks of S never appear."""
    store = _routed_store()

    result = _routed(store, candidates=source, section_key=section)

    expected = _routed_expectation(store, source, section)
    assert expected["section_key"] == section
    assert len(result.trace.candidates) == min(count, ROUTED_POOL)
    assert {c.section_key for c in result.trace.candidates} == {section}
    assert {chunk.metadata["section_key"] for chunk in result.chunks} == {section}
    assert result.trace.section_key == section
    assert_trace_equals(result.trace.model_dump(), expected)
    assert [chunk.id for chunk in result.chunks] == expected["kept_ids"]
    all_ids = {c.chunk_id for c in result.trace.candidates}
    assert all_ids.isdisjoint({"msft-risk-0", "aapl-10q-risk-0"})


def test_a_routed_search_sends_one_rerank_request_over_the_sections_candidates(
    foundry_rerank: Any,
) -> None:
    """test-plan §25: Section-routed candidates (one rerank call over the section's candidates)."""
    store = _routed_store()

    result = _routed(store, section_key=RISK)

    requests = foundry_rerank.requests
    assert len(requests) == 1
    assert requests[0].body["documents"] == [
        chunk.text
        for chunk in store.search(
            QUERY,
            filters=SearchFilters(ticker="AAPL", filing_type="10-K", section_key=RISK),
            n_results=ROUTED_POOL,
        ).chunks
    ]
    assert len(result.chunks) == TOP_K


@pytest.mark.parametrize("source", ["dense", "hybrid"])
def test_a_section_with_no_chunk_for_the_ticker_falls_back_to_the_whole_filing(
    foundry_rerank: Any, source: str
) -> None:
    """test-plan §25: Section-routed candidates (if the sectioned search returns no candidates, the
    candidates come from the same search without the section filter and the trace's `section_key`
    is null): `market_risk` is in the index only for MSFT and for an AAPL 10-Q, so the AAPL 10-K
    search falls back to its whole filing, still under the ticker and filing-type filters, with one
    rerank request."""
    store = _routed_store()
    store.points.append(make_point("msft-market-0", "supply chain", MKT, ticker="MSFT"))
    store.points.append(make_point("aapl-10q-market-0", "supply chain", MKT, filing_type="10-Q"))

    result = _routed(store, candidates=source, section_key=MKT)

    expected = _routed_expectation(store, source, MKT)
    assert expected["section_key"] is None
    assert result.trace.section_key is None
    assert_trace_equals(result.trace.model_dump(), expected)
    whole = _routed(store, candidates=source)
    assert [c.chunk_id for c in result.trace.candidates] == [
        c.chunk_id for c in whole.trace.candidates
    ]
    assert len(result.trace.candidates) == ROUTED_POOL
    assert MKT not in {c.section_key for c in result.trace.candidates}
    assert {c.chunk_id for c in result.trace.candidates}.isdisjoint(
        {"msft-market-0", "aapl-10q-market-0", "msft-risk-0", "aapl-10q-risk-0"}
    )
    assert len(foundry_rerank.requests) == 2  # routed + the unrouted check


def test_a_ticker_with_no_chunks_at_all_gives_an_empty_result_with_no_section(
    foundry_rerank: Any,
) -> None:
    """test-plan §25: Section-routed candidates (no candidates even without the section filter ->
    empty result, trace `section_key` null) and Retrieval trace (no candidates -> no rerank
    request)."""
    store = _routed_store()

    result = _routed(store, ticker="NVDA", section_key=RISK)

    assert result.chunks == []
    assert result.trace.candidates == []
    assert result.trace.section_key is None
    assert foundry_rerank.requests == []


def test_without_a_section_key_candidates_result_and_trace_are_as_before_with_a_null_section(
    foundry_rerank: Any,
) -> None:
    """test-plan §25: Section-routed candidates (`section_key` None leaves candidates, result and
    trace as before FR.1 apart from `section_key` = null)."""
    store = _routed_store()

    result = _routed(store)

    expected = _routed_expectation(store, "dense", None)
    assert result.trace.section_key is None
    assert result.trace.model_dump()["section_key"] is None
    assert_trace_equals(result.trace.model_dump(), expected)
    assert [chunk.id for chunk in result.chunks] == expected["kept_ids"]
    assert {c.section_key for c in result.trace.candidates} == {BIZ}


def test_a_routed_result_returns_the_stores_own_chunks(foundry_rerank: Any) -> None:
    """test-plan §25: Section-routed candidates (the returned chunks are the store's chunks,
    reranked): text and metadata of a routed result's chunks equal the store's."""
    store = _routed_store()

    result = _routed(store, section_key=MDA)

    stored = {point.id: point for point in store.points}
    for chunk in result.chunks:
        assert isinstance(chunk, RetrievedChunk)
        assert chunk.text == stored[chunk.id].text
        assert {k: chunk.metadata[k] for k in stored[chunk.id].metadata} == stored[
            chunk.id
        ].metadata
