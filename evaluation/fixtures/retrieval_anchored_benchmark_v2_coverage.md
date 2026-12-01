# Coverage report — retrieval_anchored_benchmark_v2

Source: `evaluation/fixtures/retrieval_anchored_benchmark_v2.json`, validated against `evaluation/fixtures/source_sections/` (release `alpha-evidence:0.2.0`). Chunks for the straddle check come from the ingestion chunker on the same release (687 chunks).

- Cases: 88 (AAPL 28, MSFT 28, NVDA 32): the 75 v1 cases unchanged, plus 13 cases on recovered Risk Factors text (AAPL 4, MSFT 4, NVDA 5)
- Anchors: 155 (138 from v1, 17 new)
- answer_intent: comparison 9, factual 24, financial_performance 9, risk 38, section_specific 8

## Cases per ticker x section (a multi-section case counts in each of its sections)

| Ticker | business | risk_factors | md&a | market_risk |
| --- | --- | --- | --- | --- |
| AAPL | 7 | 12 | 7 | 4 |
| MSFT | 7 | 12 | 7 | 4 |
| NVDA | 9 | 13 | 8 | 4 |

## Recall ceiling

Anchors not wholly inside any single benchmark chunk: 0 of 155.

## Notes

- The 13 new cases lie beyond the old 50,000-character cut; none of their anchors occurs in the v1 text of the same section. They were drafted from filing text, without retrieval rankings.
- `nvda-recovered-customer-tiers` and `nvda-recovered-h20-vs-h200`: some anchor text also occurs in other sections of the same filing; the matcher counts only the labelled `risk_factors` chunk.
- The new cases are few (13) and all in Risk Factors; a per-group number on them has low power.
- The 17-case live supplement (other filings and tickers) is not part of this fixture.
