"""Report what the filings step's topic queries retrieve at candidate pools of 15 and 50, and routed.

Runs the app's four topic queries for each ticker through `search_reranked` on one index, keeping
the top 3 per pool and for a pool of 15 drawn from the topic's section (`15_routed`), and reports
the pools' agreement and how often the top 3 sit in the topic's expected section (docs/test-plan.md §25, docs/sprint-plan.md FR.0 and FR.1). No chunk text is kept.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from app.agents.graph import FILING_TOPIC_QUERIES, FILING_TOPIC_SECTIONS
from app.components.retrieval.embeddings import embedding_identifier
from app.components.retrieval.opensearch_store import OpenSearchVectorStore
from app.components.retrieval.reranked_hybrid_retrieve import (
    FoundryCohereReranker,
    RerankerLike,
    search_reranked,
)

POOLS = (15, 50)
ROUTED = "15_routed"
ROUTED_POOL = 15
TOP_K = 3
DEFAULT_TICKERS = ("AAPL", "MSFT", "NVDA")
# Topic names, in FILING_TOPIC_QUERIES order.
TOPICS = ("overview", "risk", "financial_performance", "competition")


def _company_name(store: Any, ticker: str) -> str:
    """The indexed name of the ticker's top dense hit, else the ticker (as the filings step)."""
    hits = store.search_by_ticker(ticker, ticker=ticker, n_results=1).chunks
    names = (chunk.metadata.get("company_name") for chunk in hits)
    return next((str(name) for name in names if name), ticker)


def run_app_filings_workload(
    store: Any,
    tickers: Sequence[str],
    *,
    reranker: RerankerLike | None = None,
    collection: str,
) -> dict[str, Any]:
    reranker = reranker or FoundryCohereReranker()
    cases: list[dict[str, Any]] = []
    for ticker in tickers:
        company = _company_name(store, ticker)
        for template, topic in zip(FILING_TOPIC_QUERIES, TOPICS, strict=True):
            section = FILING_TOPIC_SECTIONS[template]
            query = template.format(company=company)
            case: dict[str, Any] = {
                "ticker": ticker,
                "topic": topic,
                "query": query,
                "expected_section": section,
            }
            for arm, pool, section_key in (
                *((str(pool), pool, None) for pool in POOLS),
                (ROUTED, ROUTED_POOL, section),
            ):
                result = search_reranked(
                    store,
                    query=query,
                    ticker=ticker,
                    top_k=TOP_K,
                    candidates="dense",
                    candidate_pool=pool,
                    reranker=reranker,
                    section_key=section_key,
                )
                assert result.trace is not None
                case[arm] = {
                    "top3": [
                        {
                            "chunk_id": chunk.id,
                            "section_key": chunk.metadata.get("section_key"),
                            "rerank_score": chunk.metadata["reranker_score"],
                        }
                        for chunk in result.chunks
                    ],
                    "trace": result.trace.model_dump(),
                }
            kept = [{row["chunk_id"] for row in case[arm]["top3"]} for arm in (*map(str, POOLS), ROUTED)]
            case["top3_agreement"] = len(kept[0] & kept[1]) / TOP_K
            routed = case[ROUTED]
            routed["top3_agreement_vs_50"] = len(kept[2] & kept[1]) / TOP_K
            routed["short_pool"] = len(routed["trace"]["candidates"]) < ROUTED_POOL
            routed["fallback"] = routed["trace"]["section_key"] is None
            cases.append(case)

    section_hit_rate = {}
    for arm in (*map(str, POOLS), ROUTED):
        rows = [(case["expected_section"], row) for case in cases for row in case[arm]["top3"]]
        section_hit_rate[arm] = (
            sum(row["section_key"] == section for section, row in rows) / len(rows)
            if rows
            else None
        )
    return {
        "provenance": {
            "collection": collection,
            "embedding_model": embedding_identifier(),
            "reranker": reranker.identity,
        },
        "cases": cases,
        "summary": {
            "mean_top3_agreement": (
                sum(case["top3_agreement"] for case in cases) / len(cases) if cases else None
            ),
            "section_hit_rate": section_hit_rate,
            "routed_mean_top3_agreement": (
                sum(case[ROUTED]["top3_agreement_vs_50"] for case in cases) / len(cases)
                if cases
                else None
            ),
            "routed_short_pools": sum(case[ROUTED]["short_pool"] for case in cases),
            "routed_fallbacks": sum(case[ROUTED]["fallback"] for case in cases),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Report the app's filings queries at pools 15 and 50 and section-routed."
    )
    parser.add_argument("--collection", required=True, help="OpenSearch index to search.")
    parser.add_argument("--ticker", action="append", dest="tickers", help="Repeatable.")
    parser.add_argument("--output", type=Path, required=True, help="Report JSON to write.")
    args = parser.parse_args(argv)

    store = OpenSearchVectorStore(index_name=args.collection)
    if store.count == 0:
        raise SystemExit(f"Collection {args.collection!r} is empty; build the index first.")
    report = run_app_filings_workload(
        store, args.tickers or DEFAULT_TICKERS, collection=args.collection
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved app filings workload report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
