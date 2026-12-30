# retrieval-benchmark.md — Retrieval Benchmark Methodology

> **Authority:** Canonical home for fixture schema, gold-label matcher, metric formulas, validator, and paired-comparison policy. Source-of-truth rank 4 (SPEC §0); authoritative for fixture/metric/comparison questions even though sprint-plan.md controls sequencing.
> **Status:** Canonical methodology specified. This anchored, graded methodology is the **committed Gate-A target** (decision 2026-06-04, raise-code-to-spec).
> **Implemented precursor (not Gate-A trustworthy):** the current `evaluation/validate_retrieval_fixture.py` + `evaluation/fixtures/retrieval_shared_benchmark_v1.json` (72 keyword/`expected_sections` cases) are a working pre-cursor with **no content anchors, no graded relevance, and no anchor-in-source cache**. Useful for fast iteration but they do **not** satisfy this doc; any "retrieval got better" claim made on them is provisional. S2 upgrades the fixture to content-anchored graded labels (new `fixture_version`), adds the source-section cache + builder, and extends the validator with the anchor-in-source lie detector before Gate A is claimed.

The benchmark is the credibility centerpiece of this project. Its job is to let us say "retrieval got better" or "the backends tie" and mean it. The single rule behind every decision in this doc: **the oracle must be deterministic ground truth, decoupled from implementation details.** We label immutable source content, not pipeline artifacts, and we compare strictly paired.

---

## 1. Why content-anchored, graded labels

A gold label defines what counts as a relevant retrieved chunk. Labeling by exact `chunk_id` couples the oracle to chunking parameters; re-chunk and every label rots. Labeling by section alone is too coarse for filings: a 10-K `risk_factors` section can span dozens of chunks.

The robust alternative: anchor each label to **immutable source content** — accession, canonical section, and a verbatim sentence — plus a **graded relevance**. Resolve to chunks at scoring time. This decouples the oracle from chunking, makes NDCG honest, and lets the validator mechanically verify every label against source before it corrupts a benchmark.

Do **not** use an LLM judge to decide chunk relevance at scoring time. That reintroduces nondeterminism into the place that must stay fixed. LLM-as-judge is reserved for answer quality at S6.

---

## 2. Fixture schema

File: `evaluation/fixtures/retrieval_shared_benchmark_v1.json`

```json
{
  "fixture_version": "retrieval_shared_benchmark_v1",
  "generated_at": "2026-06-03T00:00:00Z",
  "embedding_model": "<model-id@version>",
  "cases": [
    {
      "case_id": "aapl-risk-001",
      "ticker": "AAPL",
      "query": "What supply-chain concentration risks does Apple disclose?",
      "filters": {
        "ticker": "AAPL",
        "filing_type": "10-K",
        "section_key": "risk_factors",
        "filing_date_from": null,
        "filing_date_to": null,
        "accession_number": null
      },
      "expected_sections": ["risk_factors"],
      "answer_intent": "risk",
      "gold_evidence": [
        {
          "accession_number": "0000320193-23-000106",
          "section_key": "risk_factors",
          "anchor_text": "<verbatim distinctive sentence from the filing>",
          "relevance": 2
        }
      ],
      "expected_keywords": ["supply", "concentration"],
      "notes": "optional"
    }
  ]
}
```

Field rules:

- `case_id` — unique.
- `ticker` — uppercase and in the known set.
- `filters` — a `SearchFilters` object; nulls allowed.
- `expected_sections` — must equal the set of `section_key`s across `gold_evidence`.
- `answer_intent` ∈ `{factual, comparison, risk, financial_performance, section_specific}`.
- `gold_evidence` — non-empty list. Each item has `accession_number`, canonical `section_key`, verbatim `anchor_text` of at least 8 words, and `relevance` ∈ `{1, 2}`.
- `expected_keywords` — optional secondary metric input.
- `embedding_model` — fixture-level; recorded so backend comparisons are embedding-matched.

---

## 3. Matcher

Scoring is chunk-independent: a label resolves to whichever chunks contain its anchor.

Normalization applied to both anchor and chunk text:

```text
norm(t) = NFKC(t)
        |> casefold
        |> map curly quotes/dashes to ascii
        |> collapse whitespace runs to a single space
        |> strip
```

Predicates:

```text
hit(c, g) = c.accession_number == g.accession_number
            AND c.section_key == g.section_key
            AND norm(g.anchor_text) is a substring of norm(c.text)

section_hit(c, g) = c.accession_number == g.accession_number
                    AND c.section_key == g.section_key
```

**Straddle rule:** an anchor counts as a hit only if it is wholly contained in a single chunk. If chunking splits the anchor sentence across chunks, it is a miss. That is acceptable because the benchmark should expose granularity failures rather than over-credit them.

---

## 4. Metrics

Computed per case at `K ∈ {5, 10}`. `R_K` is the ordered top-K retrieved chunks; `G` is the case's gold set.

```text
covered@K(g)        = exists c in R_K : hit(c, g)
pass@K              = 1 if any g in G is covered else 0
recall@K            = count(covered gold items) / count(G)
precision@K         = count(retrieved chunks that hit any gold item) / K
first_relevant_rank = min rank r where R[r] is a gold-hit chunk; null if none
mrr@K               = 1 / first_relevant_rank if first_relevant_rank <= K else 0
section_recall@K    = distinct gold (accession, section) pairs with section_hit in R_K / distinct gold section pairs
keyword_hit_rate    = expected keywords present in concatenated R_K text / expected keywords
```

**NDCG@K:** each chunk's gain is the relevance of the best uncredited anchor it satisfies. Each anchor is counted once.

```text
gain(R[i]) = max relevance(g) among uncredited gold anchors hit by R[i], else 0
DCG@K      = sum_i gain(R[i]) / log2(i + 1)
IDCG@K     = ideal DCG from gold relevance values, capped at K
NDCG@K     = DCG@K / IDCG@K, or 0 if IDCG@K == 0
```

Determinism: ties in retrieval score are broken by `evidence_id` ascending.

**Amendment 2026-10-22 (S2-T01, owner-approved).** Pins down what the formulas above leave open; no metric changes meaning.

- Ranks are 1-based: `R[1]` is the top result, `first_relevant_rank` ∈ {1..K} or `null`, and DCG sums `i = 1..K`.
- `keyword_hit_rate@K`, at each K: the share of `expected_keywords` whose `norm()` (§3) is a substring of the `norm()` of the concatenated `R_K` text. `null` when the case has no `expected_keywords`; `null` cases are left out of means.
- `precision@K` divides by K even when fewer than K chunks come back.
- `evidence_id` is the chunk's `chunk_id` (`<accession>_<section_key>_<chunk_index:03d>`). Order: score descending, then `chunk_id` ascending.

---

## 5. Fixture validator

File: `evaluation/validate_benchmark_fixture.py`. A fixture that fails validation never reaches a benchmark. Each failure names the offending `case_id` and rule.

Checks:

- Unique `case_id`s.
- Uppercase known ticker.
- `section_key` ∈ `{business, risk_factors, md&a, market_risk}`.
- Non-empty `gold_evidence`.
- `relevance` ∈ `{1, 2}`.
- `anchor_text` ≥ 8 words.
- `expected_sections` equals the set of gold section keys.
- `answer_intent` in allowed enum.
- `--min-cases`, default 50.
- Per-ticker and per-section coverage.
- **Anchor-in-source:** normalized anchor text must appear in normalized source-section text.

The anchor-in-source check is the lie detector. Stale, typoed, or hallucinated labels fail validation instead of silently poisoning the benchmark.

---

## 6. Source-section cache

The validator reads source text from a committed cache, not the live store.

- Path: `evaluation/fixtures/source_sections/<accession_number>_<section_key>.txt`
- Builder: `evaluation/build_source_section_cache.py`
- Parser: same `edgartools` parse as ingestion.

If parser output changes, rebuild the cache and re-validate the fixture in the same change.

---

## 7. Benchmark runner and result files

File: `evaluation/run_retrieval_benchmark.py`. Produces one result file per `(backend, retrieval_method)`.

Rules:

- Every `case_id` present.
- `retrieval_method` and `mode` labeled and validated.
- Per-case retrieved chunk provenance preserved.
- `first_relevant_rank` emitted as `null` on miss.
- Cold and warm latency captured separately.
- Determinism per §4.
- Rerank methods record per case `trace` (FR.0, 2026-11-24): the cold search's candidate pool with each candidate's dense rank and score, rerank rank and score, and the derived dense score gap (rank 1 minus rank min(15, n)), pool sections and kept dense ranks. No chunk text.

---

## 7a. Miss diagnostics (S5.1, 2026-11-14)

A diagnostic report over one result file. It explains misses; it is not a metric and makes no comparison claim, so §8 does not apply to it.

- **Miss:** a gold anchor not covered at K=10 (§4). Partial cases contribute their uncovered anchors.
- **Chunks:** rebuilt offline from the result's `evidence_release` with the ingestion chunker recorded in its provenance. The report refuses to build unless every retrieved `chunk_id` exists in the rebuild and the §3 matcher on the rebuilt text reproduces every stored `gold_hit`.
- **Classes**, first match wins:
  1. `boundary_split`: no rebuilt chunk of the gold section wholly contains the anchor (§3 straddle rule).
  2. `section_miss`: no top-10 chunk comes from the gold (accession, section).
  3. `vocabulary_gap`: section reached; the share of the query's content tokens found in the anchor chunk's text is below 0.5 (the verifier's token-overlap score; the highest over anchor chunks).
  4. `ranking`: section reached; overlap ≥ 0.5.
- **Dense rank:** the anchor chunk's rank in a dense top-50 search under the case's ticker and filing-type filters, from a pool file collected once and committed with the report. It shows whether the chunk is reachable by a larger candidate pool; it is not the section-aware rank.
- **Candidates**, counted by misses addressed: section prior / intent routing ← `section_miss`; hybrid dense + BM25 (S5.2) ← `ranking`; rerank (S5.3) ← any non-`boundary_split` miss with a dense rank ≤ 50; chunking ← `boundary_split`; query rewriting ← `vocabulary_gap` (outside S5, listed for completeness). A miss can count for several candidates.
- The overlap threshold 0.5 and the pool depth 50 were declared before the first report was generated.
- **Pool from the trace (FR.0, 2026-11-24):** when no pool file is given and the result's cases carry `trace` (§7), the dense rank is read from the trace's candidates and the report records the trace's candidate pool as `dense_pool_depth`, so a pool-15 result reports ranks only to 15. A pool file still takes precedence; results without traces need one as before.

## 7b. Hybrid dense + BM25 (S5.2, declared 2026-11-15 before any run)

- **Method `hybrid`:** one OpenSearch `hybrid` query with two subqueries, BM25 `match` on the chunk text and k-NN on the vector field, both under the same ticker and filing-type filters, fused by a search pipeline. Same fixture, K, index and embedding as the baseline.
- **Fusion (fixed, never tuned on the fixture):** `normalization-processor`, `min_max` normalisation, `arithmetic_mean` combination, weights 0.5 BM25 / 0.5 k-NN.
- **Baseline:** the CM-6e R4 result (`gate_c_foundry-cohere-embed-v5-fast_opensearch_section_aware_retrieval_anchored_benchmark_v1.json`), method `section_aware`. Method is the only axis (§8).
- **Attribution:** `section_aware` boosts the inferred section and `hybrid` does not. Per S5.1 the boost itself displaces dense hits on 29 misses, so a delta answers "does hybrid beat section_aware", not "does BM25 help".
- **App switch (owner 2026-11-15):** the app's retrieval step is plain dense (`search_by_ticker` → `search()` under a ticker filter), not `section_aware`. Before the app moves to `hybrid`, a second paired comparison, `hybrid` vs `dense` on the same index (both under the case's ticker and filing-type filters, method the only axis), must pass the same adoption rule.
- **Adoption rule:** adopt iff the lower bound of the 95% bootstrap CI of the paired delta (hybrid − baseline) is ≥ −0.03 for both `recall@10` and `section_recall@10` (the §9 rule reused). Otherwise `section_aware` stays. Latency is reported beside the result, not folded into it.

---

## 7c. Rerank (S5.3, declared 2026-11-15 before any run)

- **Methods:** `dense_rerank` and `hybrid_rerank`. Each takes the store's top 50 for the case (dense `search()` or `search_hybrid()`, under the case's ticker and filing-type filters), sends them to Cohere Rerank v5 fast on Foundry (`cohere-rerank-v5-fast`) in one call, and keeps the 10 the reranker scores highest. No section or keyword prior. Same fixture, index, embedding and K as §7b.
- **G1, rerank on in the app:** `dense_rerank` vs `dense` (the app's method; §7b app switch failed). Adopt iff the 95% bootstrap CI lower bound of the paired delta is > 0 for `recall@10` and ≥ −0.03 for `section_recall@10`, and rerank costs ≤ $0.002 per query.
- **G2, candidate source:** `hybrid_rerank` vs `dense_rerank`. `hybrid_rerank` wins only if its `recall@10` CI lower bound is > 0; otherwise `dense_rerank`, which keeps the app on the search it runs.
- **Cost:** Foundry bills rerank by input tokens (probe 2026-11-15: `billed_units.input_tokens`). Declared price ≤ $0.02 per 1M tokens (Microsoft's v5 announcement), with $2 per 1,000 searches (the v4 Fast price list) as the upper bound behind the $0.002 budget. Cost per query is estimated from the request size (ceil(chars/4) tokens; 50 chunks of 1,000 characters ≈ 12,500 tokens).
- **Throughput:** the deployment allows 20 requests and 20,000 tokens per minute (probe 2026-11-15), so the client paces rerank calls to ≤ 18 per minute and ≤ 18,000 estimated tokens per minute; a 75-case run takes about 100 minutes. Latency is reported but measures the embedding and rerank pacers, so no search-latency claim is made.

## 7d. Rerank candidate pool (FILINGS-LATENCY, declared 2026-11-23 before any run)

- **Method:** `dense_rerank_15`, identical to `dense_rerank` (§7c) except that it reranks the store's top 15 dense candidates instead of 50. Same fixture, index, embedding, reranker deployment and K as §7c.
- **Comparison:** `dense_rerank_15` vs `dense_rerank`, paired per §8 (bootstrap seed 13, 10,000 samples). The only axis is the candidate pool.
- **Use:** recorded, not a gate; the owner adopted 15 for the app's filings step on latency grounds (ADR-0011 amendment 2026-11-23). If the 95% CI upper bound of the paired `recall@10` delta is below 0, the owner revisits the pool size.
- **Result (2026-11-23, code a60d7c6, AOSS at `1x`):** baseline `evaluation/results/s7d_foundry-cohere-embed-v5-fast_opensearch_dense_rerank_retrieval_anchored_benchmark_v1.json` (a fresh 50-candidate run; every summary metric equals the §7c file), candidate `…_dense_rerank_15_…`, comparison `s7d_dense_rerank_15_vs_dense_rerank_compare.txt`, `--strict-case-ids`, shared 75. `recall@10` 0.9511 → 0.8889, paired delta −0.0622, 95% CI [−0.1178, −0.0156] (wins/ties/losses 1/66/8); `pass@10` 1.0000 → 0.9333 (0/70/5); `ndcg@10` −0.0474 [−0.0928, −0.0087]; `section_recall@10` −0.0133 [−0.0400, +0.0000]. The CI upper bound is below 0, so the pool size goes back to the owner. Item level: the five pass losses (aapl-cmp-001, msft-biz-004, msft-mkt-004, nvda-biz-002, nvda-risk-005) have no gold in the dense top 10 (§7c dense file), so their gold sits deeper in the 50-candidate pool and falls outside 15; three more cases lose one of two or three gold chunks (aapl-mda-003, nvda-mda-002, nvda-mda-004); one gains (nvda-mda-003). Cold-query latency p50 fell 83% (pacing included); warm latency CI spans 0.
- **Owner decision (2026-11-23):** keep 15. The loss is traced instead: why the gold for these cases is not in the dense top 10 (chunking, embedding, or the fact's position inside a long chunk).
- **Trace (2026-11-23, offline, chunks rebuilt from `alpha-evidence:0.1.0` with the §7a rebuild):** 13 anchors in the 8 losing cases. Chunking boundaries are not the cause: every anchor sits whole inside one chunk. Position is not the cause: chunks are short (median 794, max 1,000 characters) and missed anchors sit anywhere from the start (0.00) to the end (0.85) of their chunk. The pattern is paraphrase: the queries reword the filing ("manufacture its own chips" vs "fabless", "young companies" vs "private companies", "adverse market shocks" vs "hypothetical changes in market rates"), query–gold token overlap is 0.00–0.27, and the dense scores are flat (top 1 vs rank 10 differ by 0.015–0.06), so a paraphrased gold lands past rank 15 while the reranker puts it at rank 1–4 of 50. Section reach compounds it on `msft-mkt-004`: no `market_risk` chunk reaches the dense top 10. Not measured: the exact dense rank of each gold (needs a live dense search 50 deep).

## 7e. Section floor in the candidate pool (FR.1, owner 2026-12-28, declared before any run)

- **Method `dense_rerank_15_section_floor`:** start from the store's dense top 15 under the case's ticker and filing-type filters (the `dense_rerank_15` pool). For each canonical section (`business`, `risk_factors`, `md&a`, `market_risk`) with no chunk in that pool, take the section's best dense chunk (one dense search under the same filters plus the section). Missing sections are added in order of that chunk's dense score, highest first (ties: section key); each addition removes the lowest-ranked chunk of the section with the most chunks in the pool at that moment (ties: the section whose lowest chunk ranks lower). A section with no chunk in the filing adds nothing. The pool, at most 15 chunks, is ordered by dense score (ties: chunk id), reranked in one call, and the best 10 are kept. Within a section dense order never changes; at most 3 dense hits are displaced.
- **Why a floor, not a round-robin (owner, 2026-12-28):** a 15-slot round-robin over four sections leaves 3–4 slots per section and displaces dense hits inside the gold section, the mechanism that sank `section_aware` (§7a, §7b). The variant was chosen before any run; no variant was scored against the `rb2` losses.
- **Baseline:** `rb2` `dense_rerank_15` (§10.1): same index, fixture v2, embedding, reranker and K. The only axis is the candidate pool's composition (`retrieval_method`, §8).
- **Adoption** (sprint-plan FILINGS-RECALL comparative analysis): the 95% CI lower bound of the paired delta is > 0 for `recall@10` and ≥ −0.03 for `section_recall@10`; `dense_rerank` (0.9470) is reported as the ceiling. Item level: each of the nine `rb2` losses with its gold's global dense rank and pass@10 before and after. The 75 carried-over and the 13 recovered cases are reported per group as description.
- **Diagnostics:** §7a of the candidate result reads dense ranks from the `rb2` 50-deep pool file (global dense rank), not from the trace.
- **Trace scale:** for this method, and for section-routed app queries, the trace's `dense_rank`, `dense_score_gap` and `kept_dense_ranks` are ranks inside the pool the reranker saw (section-filtered for the app), not the FR.0 whole-filing dense scale. Before/after distributions are reported with that caveat and are not read as a gain. The trace records `section_key`, the section filter applied (null = whole filing).
- **App** (changed only if the fixture rule passes and the owner accepts the workload): each topic query reranks its own section's dense top 15 under the ticker filter, K 3: overview and competition → `business`, risk → `risk_factors`, financial performance → `md&a`. A section with no chunk for the ticker → that query searches the whole filing. The rerank-fallback dense path routes by the same rule.
- **App workload:** the 12 topic queries routed at pool 15, against the same run's unrouted pool-50 top 3 (agreement; that run's unrouted pool-15 and pool-50 top 3 must equal the `rb2` workload file's, else the run is not used), with the number of routed pools holding fewer than 15 candidates and of whole-filing fallbacks. Section hit rate is 100% by construction when routed; it is reported, not read as a gain.
- **Live:** one cold NVDA run after the app change; filings step within 5 s of 36.7 s (FILINGS-LATENCY).
- **Cost:** one extra embedding call per missing section per case; one rerank call per case, as `dense_rerank_15`.
- **Result (2026-12-29, code eebccde, AOSS at `1x`, owner-run):** candidate `evaluation/results/fr1_…_dense_rerank_15_section_floor_…_v2.json`, comparison `fr1_section_floor_vs_dense_rerank_15_compare.txt`, `--strict-case-ids`, shared 88. `recall@10` 0.8883 → 0.8939, paired delta +0.0057, 95% CI [−0.0170, +0.0341] (1/86/1); `section_recall@10` +0.0114 [0.0000, +0.0341]; `pass@10` 0.9432 → 0.9545, +0.0114 [0.0000, +0.0341]. The `recall@10` lower bound is not > 0, so the rule fails. Item level: one win, `msft-mkt-004` (the one `section_miss`; the added `market_risk` chunk is its gold); one loss, `nvda-recovered-h20-vs-h200` (a gold at pool rank 15 displaced by an added `market_risk` chunk); the other eight `rb2` losses are unchanged, their golds at dense rank 16–39 inside the right section. 84 of 88 pools changed (74 `market_risk` additions; displaced dense ranks 10–15). Diagnostics (`rb2` 50-deep pool): 19 misses, all `vocabulary_gap`. Latency: cold +2.85 s (+65%) [+1.88, +3.80] s, warm +3.18 s, from the extra section searches (pacing included). Against `dense_rerank` (pool 50): `recall@10` −0.0530 [−0.0966, −0.0152].
- **Owner decision (2026-12-29):** adopt the floor only if its latency stays at the `rb2` level; it is higher, so the floor is rejected. FR.1 is not adopted; the app is unchanged (no section routing), and FR.2 compares against `rb2` `dense_rerank_15`. App workload, for the record: unrouted arms equal `rb2`; routed top-3 agreement with pool 50 0.722, no short pools, no fallbacks.

## 7f. Contextual chunk text (FR.2, owner 2026-12-29, declared before any run)

- **Index text `header_v1`:** each chunk is embedded as a header, a blank line and the chunk text. Header: `{company} {form} for the fiscal year ended {report_date}. {item title}.` `company` is the filing's company name (the ticker when absent), `form` its filing type, `report_date` the period end the filing covers (without one: `{company} {form}. {item title}.`). Item titles (owner 2026-12-29, full 10-K titles): `business` → "Item 1. Business", `risk_factors` → "Item 1A. Risk Factors", `md&a` → "Item 7. Management's Discussion and Analysis of Financial Condition and Results of Operations", `market_risk` → "Item 7A. Quantitative and Qualitative Disclosures About Market Risk"; any other section → its display name. The parser keeps no sub-headings, so none is added. No model call; deterministic.
- **Unchanged:** stored chunk text, chunk IDs, metadata (apart from `index_text` = `header_v1`), citations, the reranker's input (the stored text), queries and their embedding. The gold labels stay valid. Chunks of an index built before FR.2 carry no `index_text` and count as `chunk`.
- **Index:** `sec_filings_bench_alpha_evidence_0_2_0__foundry-cohere-cohere-embed-v5-fast-1024__header_v1` on AOSS at `1x`, built from `alpha-evidence:0.2.0` (the §10.1 corpus, 687 chunks, the same chunk IDs as the `rb2` index), same embedding model and dimensions.
- **Method and baseline:** `dense_rerank_15` on the new index vs `rb2` `dense_rerank_15` (§10.1). The only axis is the index text (§8). `dense_rerank` on the `rb2` index (0.9470) is reported as the ceiling.
- **Adoption** (sprint-plan FILINGS-RECALL comparative analysis): the 95% CI lower bound of the paired delta is > 0 for `recall@10` and ≥ −0.03 for `section_recall@10`. Item level: each of the nine `rb2` losses with its gold's dense rank in both indexes and pass@10 before and after.
- **Latency:** paired cold and warm latency against the baseline is reported beside quality; the owner decides on it (owner 2026-12-29). FR.2 adds no query-time call.
- **Diagnostics:** §7a of the candidate with a 50-deep dense pool collected on the new index (dense ranks change with the vectors, so the `rb2` pool does not apply).
- **App workload:** the 12 topic queries, unrouted, pools 15 and 50 on the new index, against the `rb2` workload file (top-3 agreement, section hit rate, trace distributions); the owner judges.
- **App** (only if adopted): live ingestion builds `header_v1` chunks, the index release is bumped and the indexed tickers are re-ingested (owner, cloud change).
- **Cost:** one re-embed of 687 chunks; one fixture run (~$0.1); one 50-deep pool; one workload run.
- **Result (2026-12-30, code 6a38725, AOSS at `1x`, owner-run, data 96fe159):** candidate `evaluation/results/fr2_…_dense_rerank_15_header_v1_…_v2.json`, comparison `fr2_header_v1_vs_dense_rerank_15_compare.txt`, `--strict-case-ids`, shared 88, axis `index_text` only. `recall@10` 0.8883 → 0.9716, +0.0833, CI [+0.0379, +0.1364], 11/77/0; `section_recall@10` +0.0114, CI [0, +0.0341]; `pass@10` 0.9432 → 1.0000; above the `rb2` pool-50 ceiling (0.9470). The adoption rule holds. All nine `rb2` losses recovered (`msft-biz-004` to 0.5, as at pool 50); gold dense ranks 16–39 → 1–13. Misses 19 → 5, all `vocabulary_gap`, none new. Latency, paired: cold −0.41 s, CI [−1.41, +0.56] s; warm +0.29 s, CI [−0.80, +1.38] s. Workload: right section in the pool-15 top 3 0.778 → 0.861; pool-15 vs pool-50 top-3 agreement 0.944 → 0.778 (risk and overview queries; every top-3 chunk still in its section).
- **Owner decision (2026-12-30):** adopted. The live index release is bumped by name: the live index becomes `sec_filings__foundry-cohere-cohere-embed-v5-fast-1024__header-v1` (the arm's index name plus the index text), built only from `header_v1` chunks, so no index mixes chunk texts; the previous live index is left in place, unused. Live ingestion builds `header_v1` chunks; each ticker is re-ingested into the new index on its first request or by the owner.

## 8. Paired comparison policy

File: `evaluation/compare_retrieval_results.py`. This is where the prior invalid-comparison lesson is enforced.

- **Fixture match:** result files must share `fixture_version`.
- **Single-axis rule:** exactly one of `{backend, retrieval_method, embedding_model, index_text}` may differ; the others must match. If more than one differs, reject. (`embedding_model` added to the set by S2-T05; §9a. `index_text` added by FR.2, §7f: the text each chunk was embedded from; a result file without it counts as `chunk`.)
- **Shared case set:** `--strict-case-ids` fails if case sets differ. Always report shared/baseline-only/candidate-only counts.
- **Paired deltas:** report baseline mean, candidate mean, paired delta, relative delta.
- **Confidence:** bootstrap CI on paired delta, at least 10k resamples, 95%.
- **Win/tie/loss:** per-case sign with small tie epsilon.
- **Misses:** null first relevant rank counts as miss.
- **Latency:** reported separately, never folded into quality means.
- **Power caveat:** echo fixture coverage effective-N.

Prohibitions:

- No comparison from unpaired files, mismatched methods, or different fixtures.
- No editing fixture or oracle to improve a result.
- No claiming quality improvement outside the confidence interval.

**Gate A fixture freeze rule:** once Gate A baseline is generated, fixture edits require fixture_version bump, re-validation, and regenerated baseline before any candidate comparison.

---

## 9. Honest expectation for backend comparison

> **Retired 2026-10-10 (owner decision, ADR-0003 addendum).** The Chroma-vs-Qdrant paired comparison will not be run. The expectation below is kept as the reason no quality claim is made for the backend choice.

With identical embeddings and `top_k`, Chroma and Qdrant are doing nearest-neighbor lookup over the same vectors. Their quality metrics are expected to tie within the confidence interval. A tie is correct, not a failure.

The legitimate case for migrating to Qdrant is operational and forward-looking: payload-index filtering and native sparse/hybrid support needed by S5. If the default switches to Qdrant on those grounds, ADR-0003 must say exactly that. No quality fairy tales. We are not running a pitch deck.

### 9.1 Qdrant → OpenSearch Serverless (CM-4, ADR-0016, 2026-10-23)

- **Arms:** baseline = the Gate A result (Qdrant, `section_aware`, `top_k` 10, `qwen3-embedding:4b`, `alpha-evidence:0.1.0`). Candidate = the same vectors, chunk IDs, text and metadata copied unchanged into an OpenSearch Serverless index, run with the same runner, method, `top_k` and fixture. Only `backend` differs. The candidate index is built at full precision (`OPENSEARCH_COMPRESSION_LEVEL=1x`), like the Qdrant baseline; the production default `32x` is a different precision and is compared against `1x` on the same backend as its own single-axis run (owner rule 2026-11-08, ADR-0014 "Verified 2026-11-08").
- **Before the run:** the index `_count` equals the source collection's count, and every gold chunk ID in the fixture resolves in the index. Both result files record the same `embedding_model` identifier; if the Gate A file's identifier differs from the canonical `provider:model:dimension` form, the baseline is regenerated first (a baseline regeneration, not a fixture change).
- **Expectation:** a tie, as above. Approximate nearest-neighbor settings that OpenSearch Serverless chooses itself (ADR-0014 decision 5) can lose some recall; that loss is what this comparison measures.
- **Tolerance (declared 2026-10-23, before any run):** OpenSearch passes if the lower bound of the 95% bootstrap CI of the paired delta (candidate − baseline) is ≥ −0.03 for both `recall@10` and `section_recall@10`. Otherwise work stops for an owner decision. No fallback backend is pre-chosen.
- **On a pass:** the candidate result becomes the retrieval baseline for every later comparison (CM-5 onward).
- **Result (2026-11-08, Gate B PASS):** `evaluation/results/gate_b_opensearch_section_aware_retrieval_anchored_benchmark_v1.json` (code 6caafb7) against the Gate A file, `--strict-case-ids`, shared 75. Every metric at K=5 and K=10 ties on every case (75/0/0 ties); paired delta and 95% CI [+0.0000, +0.0000] for `recall@10` (0.6022) and `section_recall@10` (0.7733). Item level: all 750 ranked chunk IDs identical in order; scores differ by at most 3.6e-7 (float32); no tie reorders. Before the run, `_count` 532 = source, and every gold anchor matched a chunk (the fixture's gold evidence is anchors, so "gold chunk ID resolves" was checked as "gold anchor matches", with the §3 matcher). Gate A searched exactly (Qdrant held 532 points, under its HNSW full-scan threshold), so the result also shows that Serverless HNSW at `1x` lost nothing on this corpus. Warm query latency p50 rose from 133 ms to 321 ms (local container versus a cloud round trip); it is not part of the gate. The OpenSearch file is the baseline from CM-5 on.

---

## 9a. Embedding-model bake-off (Gate C, ADR-0011)

The embedding model is a comparison axis like any other, under the same single-axis and paired policy as the rest of this document.

- Four arms (ADR-0011 amendment, 2026-10-11): the current `qwen3-embedding:4b` baseline (2560 dimensions) against Cohere Embed v4, Titan Text Embeddings V2 and OpenAI `text-embedding-3-small`, each at 1024 dimensions. Every candidate is compared with the baseline as its own pair; the three cloud arms are also compared with each other.
- Each arm applies its model's documented query and document input convention.
- Only the embedding model changes: same frozen fixture and `fixture_version`, same backend, same retrieval method and `top_k`, same matcher.
- Each candidate needs its own index built from the same chunks; `embedding_model` is recorded in every result file.
- The tolerance is declared before the run. If every candidate loses beyond it, Qwen3 stays (ADR-0011). Superseded 2026-10-23 by the CM-5 rules below.
- **CM-5 (ADR-0016, declared 2026-10-23, before any run):** every arm runs on OpenSearch Serverless. The Qwen3 arm is the CM-4 index (copied Gate A vectors); each cloud arm is a separate index built from the same chunk IDs, text and metadata. A cloud arm qualifies if the lower bound of the 95% bootstrap CI of its paired delta against Qwen3 is ≥ −0.05 for both `recall@10` and `section_recall@10`. Among qualifying arms, the highest paired-mean `recall@10` wins; if the paired CI between the top two includes 0, it is a tie and the arm with the lower embedding price per token wins. If no cloud arm qualifies, work stops for an owner decision. Qwen3 is not a fallback because it is not served in the cloud. Declared 2026-11-08 (owner, CM-5b, before any arm run): if the two prices are equal, the higher paired-mean `section_recall@10` wins; if that paired CI also includes 0, Bedrock Titan V2 wins. Prices are recorded in ADR-0011.
- No arm is measured before the Gate A fixture is frozen. Building the provider switch and the per-arm indexes earlier is allowed; running or citing a comparison is not.
- Downstream (memo-level) measurement is a second stage and never replaces this retrieval comparison: news and stock evidence replayed from a frozen evidence release, same chat model and settings, filings retrieved again per arm, repeated runs per ticker.
- A change of embedding model invalidates every earlier retrieval baseline; no retrieval-quality number carries across it.
- Rerank is a separate axis and is evaluated only after the embedding decision. Its model is Cohere Rerank v5 fast on Microsoft Foundry (amended 2026-11-07, ADR-0011; was Cohere Rerank 3.5 on Bedrock). A rerank comparison holds the backend, the embedding arm and the candidate pool fixed and changes only whether rerank is applied; result files record the reranker identity (`foundry:<deployment>`).
- **CM-5b result (2026-11-08):** no cloud arm qualified (recall@10 CI lower bound vs Qwen3: Cohere v4 −0.060, Azure 3-small −0.107, Titan V2 −0.127); Cohere v4 tied Qwen3 on both gated means. The owner overrode the rule and adopted Cohere Embed v4 — an override, not a qualification; the threshold is unchanged. Details and all six pairs: ADR-0011 "Outcome 2026-11-08".
- **CM-5b amendment (2026-11-08):** a fourth arm, Cohere Embed v5 fast on Foundry, qualifies (Δ vs Qwen3: recall@10 +0.067 [+0.007, +0.133], section_recall@10 +0.000 [+0.000, +0.000]) and is adopted as the default, superseding the v4 override. Details: ADR-0011 "Outcome 2026-11-08 (amended)".
- **CM-6e confirmation (2026-11-09):** the product arm `foundry_cohere:cohere-embed-v5-fast:1024`, built through the app's ingestion path, reproduces the CM-5b v5 result exactly (75/75 cases, all 750 ranked chunk ids identical in order, max score difference 3.8e-4) and qualifies under the rule above (Δ vs Qwen3: recall@10 +0.067 [+0.007, +0.133], section_recall@10 +0.000 [+0.000, +0.000]). This result is the R4 retrieval baseline from now on. Details: ADR-0011 "Outcome 2026-11-09 (CM-6e confirmation)".

---

## 10. Versioning

- `fixture_version` is bumped on any change to cases or labels.
- Result files carry fixture version; comparator requires a match.
- Source-section cache is versioned by accession and section path.
- `embedding_model` is recorded in fixture and result files; mismatched embedding identifiers invalidate backend comparison.

### 10.1 Corpus and fixture v2 (REBENCH, owner 2026-12-01, declared before any run)

- **Why:** the v1 corpus (`alpha-evidence:0.1.0`) holds sections cut at 50,000 characters (ADR-0004 update note 2026-12-01). A baseline on it cannot be the reference for slices built on whole filings.
- **Release:** `alpha-evidence:0.2.0`, pinned as `retrieval_corpus`; the `evidence` pointer stays on 0.1.0 (owner). Same accession numbers and the same news, quote and sentiment snapshots; the three 10-Ks re-extracted whole by the app's extractor (edgartools 5.59.1). 532 -> 687 chunks. Only the three `risk_factors` sections were cut in 0.1.0; seven other sections differ slightly between the two extractions.
- **Fixture:** `retrieval_anchored_benchmark_v2` = the 75 v1 cases unchanged plus 13 owner-provided cases on the recovered Risk Factors text (17 anchors); 88 cases, 155 anchors, every anchor whole in one chunk. The source-section cache is rebuilt in place (§6); v1 still validates against it.
- **Runs:** AOSS index `sec_filings_bench_alpha_evidence_0_2_0__foundry-cohere-cohere-embed-v5-fast-1024` at `1x`, K = 10: `dense`, `dense_rerank` (pool 50, the reference ceiling), `dense_rerank_15` (the reference for FR.1), the 50-deep dense pool with §7a diagnostics of `dense_rerank_15`, and the app filings workload.
- **Comparisons (§8, `--strict-case-ids`):** `dense_rerank_15` vs `dense_rerank`, the only axis being the pool. Reported per group as description: the 75 carried-over cases and the 13 recovered cases.
- **Not compared:** v1 results against v2 results. Corpus, fixture version and seven sections' extraction all differ, so a difference has no single cause.
