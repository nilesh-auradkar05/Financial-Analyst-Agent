# ADR-0020 — Evidence delivery and claim verification

**Status:** Proposed (2026-12-30). The owner agreed to the direction on 2026-12-30; this record takes effect when the owner approves this text for main.
**Date:** 2026-12-30
**Amends:** SPEC §§5, 7, 8.5, 11.1 (Gate D), 11.2 (text changes listed under Consequences; not yet applied).
**Related:** ADR-0004 (SEC parsing), ADR-0005 (evidence releases), ADR-0011 (embedding and rerank), ADR-0021 (uses the stored snapshot); sprint-plan S6.7 to S6.12.

## Context

A review of commit `96cfba1` on 2026-12-30 found that the memo path loses most of its filing evidence and that the runtime verifier does not separate right evidence from wrong evidence.

| Finding | Evidence |
| --- | --- |
| The model sees at most about 3,500 characters of the 10-K | `MAX_FILING_CHUNKS = 5` (`app/agents/state.py`) and a 700-character cut per source (`_format_registry_for_prompt`). 62% of the chunks of the three benchmark filings are longer than 700 characters |
| Whole sections can be missing | The five chunks are chosen by comparing rerank scores across four different queries. Applied to the FR.2 workload file (pool 15), MSFT keeps no Risk Factors chunk |
| The verifier grades text the model never saw | It reads the uncut source. Replay sources are whole sections of 2,006 to 50,000 characters; live sources are chunks of up to 1,000 characters |
| Wrong evidence passes | The 15 recorded memos of the approved baseline `20261120T225248Z-50a99c5-0dad`, re-graded with another company's filing text: 14 of 15 pass and 70 of 85 filing-only claims stay "supported" (85 of 85 as recorded) |
| Wrong direction and wrong figures pass | "Revenue decreased 12%" is supported by a source saying it increased 12%. A memo with one wrong cited figure in four claims passes at 0.75 and keeps the sentence |
| Citations do not reach the source chunk | `retrieve_sec_filings_node` drops `chunk_id` and `source_url`; a live run returns a `snapshot_hash` but does not store the evidence behind it |

S6.3 already measured the heuristic at κ 0.20 against the owner's labels. The retrieval gains of S5 and FR.2 are real on the fixture, but they sit upstream of the first two findings.

## Decision

1. **The model reads what the verifier grades.** One rendering of the citation registry is both the prompt evidence and the graded evidence. No per-source character cut, and no second, shorter copy of the sources in the prompt. A total token budget bounds the prompt; a source that does not fit is left out of both and logged.
2. **Coverage before score.** Each filing topic keeps its own best chunks. Scores of different queries are never compared to choose between them.
3. **Every citation resolves to its source.** Filing evidence carries `chunk_id`, accession number, section and source URL through the state, the registry and the API response.
4. **The snapshot is stored before drafting.** The evidence behind `snapshot_hash` is written once, by hash, before the first model call, and can be read back to re-grade the run.
5. **Reported figures come from XBRL.** Company facts (concept, period, unit, value, accession) become an evidence source, fetched through `edgartools`. Filing text explains the figures; it is no longer the only source for them.
6. **Claims are typed.** The draft returns structured claims beside the memo text: metric, period, value, unit, direction and source index for numeric claims; statement and source index for the rest.
   - Numeric claims are checked by code against the cited fact, at the claim's stated precision, including direction and period.
   - Text claims are checked for entailment by a model, once that check passes the gate below. Until then they are reported as unverified, not as grounded.
   - A contradicted claim is revised or removed. A memo that still holds one is never `completed`.
7. **The verifier must prove that it discriminates.** A mutation suite re-grades recorded memos with (a) another company's filings, (b) flipped directions and (c) altered figures. Proposed thresholds, to be confirmed before the first run: at least 95% of (b) and (c) rejected, at most 10% of the filing claims in (a) supported. The false-rejection rate on owner-labelled claims is reported beside them, so rejecting everything cannot pass.
8. **Gate D is redefined.** It closes when the mutation suite passes and agreement on a fresh owner-labelled sample reaches κ ≥ 0.85 (the S6.3 re-measure, moved ahead of deployment). Until then no grounding rate is quoted as a quality result.
9. **Retrieval has to beat no retrieval.** The new baseline compares retrieved chunks with the four whole sections in the prompt, evidence selection being the only axis. The three benchmark filings average about 41,000 tokens (495,544 characters of overlapping chunks, at 4 characters per token), so this arm is feasible.

The baseline above stays as a historical record and as the `eval-replay` reference until S6.12 replaces it.

## Alternatives considered

| Alternative | Why not |
| --- | --- |
| Raise the overlap threshold | Token overlap cannot see direction, period or company; two 10-Ks share most of their vocabulary |
| Use an LLM judge for every claim | S6.5 was not validated (κ 0.325 and 0.316). Numbers can be checked exactly, without a model |
| Continue with FR.3 query expansion | It improves ranking upstream of the cut. The app sends four fixed queries, so the fixture's reworded questions do not represent it |
| Only remove the 700-character cut | It fixes the first finding and leaves the verifier unable to detect a wrong memo |

## Consequences

- Prompt size and cost rise. S6.12 records tokens, cost and latency per arm.
- Reported grounding rates will probably fall, because the check becomes stricter. Old and new rates are not comparable.
- Replay needs a new evidence release with live-shaped chunks and XBRL facts. Releases 0.1.0 and 0.2.0 stay unchanged.
- FR.3 is cancelled.
- **Text still to change with this record:** SPEC §5 (XBRL facts, claim schema), §7 (stored snapshot, citation provenance), §8.5 (no contradicted claim in `completed`), §11.1 (Gate D), §11.2 (mutation suite); test-plan §§7, 11, 13 and 14 (new rows before each red commit).
