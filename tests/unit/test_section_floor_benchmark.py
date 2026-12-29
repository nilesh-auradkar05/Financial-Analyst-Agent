"""Trace: docs/test-plan.md §6, "`dense_rerank_15_section_floor` method (FR.1, 2026-12-28;
retrieval-benchmark §7e)"; §25 "Retrieval trace in benchmark results" (the trace is per case).

The anchored runner accepts `dense_rerank_15_section_floor`: each case is retrieved through
`search_reranked(candidates="dense_section_floor", candidate_pool=15)` under the case's ticker and
filing-type filters, K = 10; the result's `retrieval_method` and `mode` carry the method name and
each case carries its `trace`. The store is the pseudo-embedding store of
tests/unit/test_anchored_benchmark_runner.py over a corpus whose dense top 15 lacks sections the
filing has, so the floor changes the pool; the reranker is the loopback Foundry rerank fake.

Expectations: the same public search called directly (its own behavior is pinned in
tests/unit/test_section_floor.py) and properties of the pool computed from the store: size, the
sections present, which chunks came from outside the dense top 15 and that each is its section's
best.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import pytest

from app.components.retrieval.vector_store import SearchFilters
from evaluation.run_shared_retrieval_benchmark import run_anchored_benchmark
from tests.rerank_api import rerank_api
from tests.unit.fake_foundry import RERANK_DEPLOYMENT
from tests.unit.section_floor_support import CANONICAL_SECTIONS
from tests.unit.test_anchored_benchmark_runner import (
    AAPL_10Q_ACC,
    AAPL_ACC,
    MSFT_ACC,
    PseudoEmbeddingStore,
    _by_id,
    _fixture,
    _row,
)

METHOD = "dense_rerank_15_section_floor"
POOL = 15
K = 10
TRACE_FIELDS = {
    "query",
    "ticker",
    "filing_type",
    "section_key",
    "candidate_source",
    "candidate_pool",
    "candidates",
    "dense_score_gap",
    "pool_sections",
    "kept_dense_ranks",
}


# Words of the AAPL case queries, so a `md&a` or `market_risk` chunk outranks the filler once reranked.
TOPIC_WORDS = {
    "md&a": "net sales increased fiscal year services revenue iphone demand",
    "market_risk": "supply chain concentration outsourcing partners harm operating results",
}


def _floor_corpus() -> list[tuple[str, str, dict[str, Any]]]:
    """AAPL 10-K: thirty `business`, thirty `risk_factors`, three `md&a`, two `market_risk`
    chunks; MSFT: business and risk chunks and one `market_risk`; an AAPL 10-Q with `md&a` and
    `market_risk` chunks that no 10-K search may use."""
    rows = []
    for section, count in (("business", 30), ("risk_factors", 30), ("md&a", 3), ("market_risk", 2)):
        for number in range(count):
            text = f"note {section} {number} {TOPIC_WORDS.get(section, '')} results"
            rows.append(_row(f"{AAPL_ACC}_{section}_{number:03d}", text, "AAPL", AAPL_ACC, section))
    for section, count in (("business", 20), ("risk_factors", 20), ("market_risk", 1)):
        for number in range(count):
            text = f"msft {section} {number} cloud software revenue"
            rows.append(_row(f"{MSFT_ACC}_{section}_{number:03d}", text, "MSFT", MSFT_ACC, section))
    for section in ("md&a", "market_risk"):
        for number in range(3):
            text = f"quarterly {section} {number} {TOPIC_WORDS[section]} results"
            rows.append(
                _row(
                    f"{AAPL_10Q_ACC}_{section}_{number:03d}",
                    text,
                    "AAPL",
                    AAPL_10Q_ACC,
                    section,
                    "10-Q",
                )
            )
    return rows


def _filters(ticker: str, section: str | None = None) -> SearchFilters:
    return SearchFilters(ticker=ticker, filing_type="10-K", section_key=section)


def _run(store: PseudoEmbeddingStore) -> dict[str, dict[str, Any]]:
    return _by_id(
        run_anchored_benchmark(_fixture(), store, backend="qdrant", retrieval_method=METHOD)
    )


def _direct(store: PseudoEmbeddingStore, case: Any, **overrides: Any) -> Any:
    arguments: dict[str, Any] = {
        "query": case.query,
        "ticker": case.ticker,
        "filing_type": "10-K",
        "top_k": K,
        "candidates": "dense_section_floor",
        "candidate_pool": POOL,
    }
    return rerank_api.search_reranked(store, **{**arguments, **overrides})


def _dense_top(store: PseudoEmbeddingStore, case: Any) -> list[str]:
    found = store.search(case.query, filters=_filters(case.ticker), n_results=POOL)
    return [chunk.id for chunk in found.chunks]


def test_the_corpus_gives_the_floor_work_to_do(foundry_rerank: Any) -> None:
    """Guards the tests below against passing vacuously: for some AAPL case the dense top 15 lacks a
    section the filing has, so the floor pool differs from the `dense_rerank_15` pool."""
    store = PseudoEmbeddingStore(_floor_corpus())

    changed = []
    for case in _fixture().cases:
        floor = [c.chunk_id for c in _direct(store, case).trace.candidates]
        if floor != _dense_top(store, case) and set(floor) != set(_dense_top(store, case)):
            changed.append(case.case_id)

    assert "aapl-mda-001" in changed
    assert "aapl-risk-001" in changed


def test_the_method_is_labelled_and_records_the_reranker_identity(foundry_rerank: Any) -> None:
    """test-plan §6: `dense_rerank_15_section_floor` method (the result's `retrieval_method` and
    `mode` are `dense_rerank_15_section_floor`; the reranker is recorded as for the other rerank
    methods)."""
    result = run_anchored_benchmark(
        _fixture(),
        PseudoEmbeddingStore(_floor_corpus()),
        backend="qdrant",
        retrieval_method=METHOD,
        provenance={"collection": "bench_x"},
    )

    assert result["retrieval_method"] == METHOD
    assert result["mode"] == METHOD
    assert result["provenance"]["reranker"] == f"foundry:{RERANK_DEPLOYMENT}"
    assert result["provenance"]["collection"] == "bench_x"
    assert result["summary"]["n_cases"] == len(_fixture().cases)


def test_each_case_is_retrieved_through_the_floor_search_at_pool_15_and_k_10(
    foundry_rerank: Any,
) -> None:
    """test-plan §6: `dense_rerank_15_section_floor` method (each case is retrieved through
    `search_reranked` with `candidates` = `dense_section_floor` and `candidate_pool` = 15 under the
    case's ticker and filing-type filters, K = 10)."""
    store = PseudoEmbeddingStore(_floor_corpus())

    cases = _run(store)

    for case in _fixture().cases:
        direct = _direct(store, case)
        got = cases[case.case_id]["retrieved"]
        assert [r["chunk_id"] for r in got] == [chunk.id for chunk in direct.chunks]
        assert [r["rank"] for r in got] == list(range(1, len(got) + 1))
        assert len(got) == K
        assert {r["accession_number"] for r in got} <= {AAPL_ACC, MSFT_ACC}
        assert {r["section_key"] for r in got} <= set(CANONICAL_SECTIONS)
    dense = _by_id(
        run_anchored_benchmark(
            _fixture(), store, backend="qdrant", retrieval_method="dense_rerank_15"
        )
    )
    assert [r["chunk_id"] for r in cases["aapl-risk-001"]["retrieved"]] != [
        r["chunk_id"] for r in dense["aapl-risk-001"]["retrieved"]
    ]


def test_the_pool_holds_every_section_of_the_filing_and_only_best_chunks_from_outside_the_top_15(
    foundry_rerank: Any,
) -> None:
    """test-plan §6: `dense_rerank_15_section_floor` method; test-plan §25 Section floor pool
    (retrieval-benchmark §7e): per case the pool has 15 chunks of the case's own 10-K, holds every
    canonical section the filing has, and differs from the dense top 15 only by chunks that are
    their section's best dense chunk, at most 3 of them."""
    store = PseudoEmbeddingStore(_floor_corpus())

    cases = _run(store)

    for case in _fixture().cases:
        trace = cases[case.case_id]["trace"]
        pool = [c["chunk_id"] for c in trace["candidates"]]
        dense_top = _dense_top(store, case)
        assert len(pool) == POOL and len(set(pool)) == POOL
        assert trace["candidate_source"] == "dense_section_floor"
        assert trace["candidate_pool"] == POOL
        assert trace["section_key"] is None
        assert [c["dense_rank"] for c in trace["candidates"]] == list(range(1, POOL + 1))
        scores = [c["dense_score"] for c in trace["candidates"]]
        assert scores == sorted(scores, reverse=True)
        in_filing = {
            section
            for section in CANONICAL_SECTIONS
            if store.search(case.query, filters=_filters(case.ticker, section)).chunks
        }
        assert set(trace["pool_sections"]) == in_filing
        added = [chunk_id for chunk_id in pool if chunk_id not in dense_top]
        removed = [chunk_id for chunk_id in dense_top if chunk_id not in pool]
        assert len(added) == len(removed) <= 3
        for chunk_id in added:
            section = next(
                c["section_key"] for c in trace["candidates"] if c["chunk_id"] == chunk_id
            )
            best = store.search(case.query, filters=_filters(case.ticker, section), n_results=1)
            assert [chunk.id for chunk in best.chunks] == [chunk_id]
        accession = {"AAPL": AAPL_ACC, "MSFT": MSFT_ACC}[case.ticker]
        assert all(chunk_id.startswith(f"{accession}_") for chunk_id in pool)
    risk = cases["aapl-risk-001"]["trace"]
    assert Counter(c["section_key"] for c in risk["candidates"])["market_risk"] >= 1


def test_each_case_carries_the_trace_of_its_cold_search(foundry_rerank: Any) -> None:
    """test-plan §6: `dense_rerank_15_section_floor` method (each case carries its `trace`) and
    §25 Retrieval trace in benchmark results: the trace equals that of the direct search and holds
    the documented fields, `section_key` included."""
    store = PseudoEmbeddingStore(_floor_corpus())

    cases = _run(store)

    for case in _fixture().cases:
        trace = cases[case.case_id]["trace"]
        assert set(trace) == TRACE_FIELDS
        direct = _direct(store, case).trace.model_dump()
        assert [c["chunk_id"] for c in trace["candidates"]] == [
            c["chunk_id"] for c in direct["candidates"]
        ]
        assert [c["rerank_rank"] for c in trace["candidates"]] == [
            c["rerank_rank"] for c in direct["candidates"]
        ]
        assert trace["kept_dense_ranks"] == direct["kept_dense_ranks"]
        assert trace["pool_sections"] == direct["pool_sections"]


def test_each_timed_search_sends_one_rerank_request_over_the_whole_pool(
    foundry_rerank: Any,
) -> None:
    """test-plan §6: `dense_rerank_15_section_floor` method (one rerank call per search, as
    `dense_rerank_15`; cold then warm): two requests per case, each over the case's pool of 15."""
    store = PseudoEmbeddingStore(_floor_corpus())
    fixture = _fixture()

    run_anchored_benchmark(fixture, store, backend="qdrant", retrieval_method=METHOD)

    assert sorted(request.body["query"] for request in foundry_rerank.requests) == sorted(
        2 * [case.query for case in fixture.cases]
    )
    assert {len(request.body["documents"]) for request in foundry_rerank.requests} == {POOL}


@pytest.mark.parametrize("method", ["dense", "section_aware", "hybrid"])
def test_other_methods_still_carry_no_trace(method: str) -> None:
    """test-plan §6: `dense_rerank_15_section_floor` method (the other methods are unchanged)."""
    store = PseudoEmbeddingStore(_floor_corpus())

    result = _by_id(
        run_anchored_benchmark(_fixture(), store, backend="qdrant", retrieval_method=method)
    )

    assert result and all("trace" not in case for case in result.values())
