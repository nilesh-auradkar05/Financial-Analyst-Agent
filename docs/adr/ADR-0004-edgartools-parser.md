# ADR-0004 — edgartools as the SEC parser strategy

**Status:** Accepted; regression-locked at S1-T03.
**Date:** 2026-06-03
**Related:** SPEC §9, test-plan §3, sprint-plan S1.

## Context

An earlier parser produced **zero sections and zero chunks** for some filings, notably MSFT and NVDA. Retrieval cannot recover evidence ingestion never indexed. We need reliable extraction of critical 10-K sections: `business`, `risk_factors`, `md&a`, and `market_risk`, with metadata needed for citations and filtering.

## Decision

Use `edgartools` as the SEC parser strategy. Normalize extracted sections to canonical `section_key`s. Attach citation/filter metadata at ingestion and mint deterministic `chunk_id = f(accession_number, section_key, chunk_index)`.

Require section-coverage tests that assert non-zero chunks for each present critical section **through the retrieval store interface**, not parser internals. Missing optional sections must be explicit skip/xfail with reason, never silent pass.

The same `edgartools` parse builds the committed source-section cache that benchmark validation checks anchors against.

## Consequences

- Adds `edgartools` as a dependency.
- Section coverage becomes a CI gate.
- The prior MSFT/NVDA zero-section failure cannot recur undetected.
- Parser changes require updated coverage tests, rebuilt source-section cache, fixture re-validation, and an ADR/update note.

## Fallback trigger

If `edgartools` produces a measured section-coverage failure on representative tickers that cannot be resolved inside the adapter, revisit via a new ADR. Candidate fallback: paid `sec-api.io` or another parser. Do not silently swap parser strategy.

## Alternatives considered

- Raw EDGAR HTML parsing: brittle; source of the original failure class.
- Paid `sec-api.io`: reliable but adds cost and external dependency; held as fallback.
- Heavier document toolkits: more machinery than the current section-extraction job needs.

## Update note 2026-12-01 (INGEST-CAP, owner)

- **Cut removed from the parsers.** Both parsers sliced every section at 50,000 characters (first in commit 297f1bc, 2026-01-28, comment "Limit size"; no recorded decision). Measured on 2026-12-01: 14 sections of 9 tickers were cut, up to 74% of the text (META risk factors). The parsers now return whole sections.
- **One cap, in the chunk builder:** floor(95% of the embedding model's input token limit) at 4 characters per token. For Cohere Embed v5 fast (128K tokens) that is 121,600 tokens, 486,400 characters; the largest section measured is 195,513 characters. It bounds an over-run by the fallback parsers. A cut is logged as a warning and recorded on the trace. A smaller-context arm gets a smaller cap (8K tokens: about 31,000 characters).
- **Amendments excluded:** edgartools returns a 10-K/A as the latest 10-K (AMD 0000002488-26-000021, Items 7 and 15 only). The extractor asks for original 10-Ks.
- **Consequences (above):** the source-section cache, fixture and benchmark index come from the frozen release `alpha-evidence:0.1.0`, which holds the cut text. The owner ordered a new release, re-validation and a new baseline (REBENCH, sprint-plan) before FR.1.
