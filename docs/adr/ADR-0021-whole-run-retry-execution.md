# ADR-0021 — Durable execution by whole-run retry from the stored snapshot

**Status:** Proposed (2026-12-30). The owner agreed to the direction on 2026-12-30; this record takes effect when the owner approves this text for main.
**Date:** 2026-12-30
**Supersedes in part:** ADR-0017 (§1 T2 tier, §2 three-agent split, §3 checkpoints and effect journal, §4 contracts, the §5 rules on checkpoints, per-run model pinning and `graph_version`, §7 resume metrics). ADR-0017's revise loop, T3 write rule and "a memo is never evidence" stay.
**Amends:** ADR-0012 (scheduler), ADR-0013 and ADR-0015 (no LangGraph checkpointer).
**Closes:** ADR-0018, not adopted.
**Related:** ADR-0020 (stored snapshot); sprint-plan S7.7, S7.12, S10-T05, S10-T11.

## Context

ADR-0017 resumes a crashed run at the failed agent, using fenced checkpoints, an effect journal and handoff envelopes. That is seven sprints of work (S7.3 to S7.6, S7.8, S7.10, S7.12) for this saving:

- A memo costs an estimated $0.014 to generate (`docs/cloud-deployment.md` §7).
- The recorded live runs after FILINGS-LATENCY took 22 to 79 seconds for an indexed ticker, and 55 to 171 seconds when the filing had to be ingested first. Ingested chunks are already durable, so a retry does not repeat a finished ingestion.
- The demo tier is sized for about 20 sessions a month.

The real gaps are simpler. Jobs run in the API process, so a restart leaves them `running` for ever, and the job store is one JSON file that is replaced by an empty one if it cannot be parsed.

ADR-0018 adds five specialists, an MCP gateway, memory tiers and nine cache stages on top of ADR-0017. No measurement asks for them.

## Decision

1. **The unit of retry is the run.** A run that dies is started again by a new attempt.
2. **There is one resume point: the stored snapshot** (ADR-0020 §4). An attempt that finds the job's snapshot starts at drafting and calls no evidence source. Without one it starts from the beginning.
3. **The job record is the only coordination state.** A worker claims a job with one conditional write that sets `attempt + 1` and a lease, and renews the lease while it runs. The snapshot reference and the terminal result are written only while `attempt` still equals the writer's. The ADR-0013 acceptance contract and the ADR-0015 services (DynamoDB, SQS, DLQ) are unchanged.
4. **Three attempts, then `failed`.** The DLQ handler raises `attempt`, so a late worker cannot overwrite the result.
5. **Two error classes.** Temporary errors (429, 5xx, timeout) are retried inside the call, within the run deadline. Permanent ones (no 10-K, invalid filing) give their typed outcome at once.
6. **One graph.** The SPEC §8.1 graph stays; it is not split into agents. The project describes itself as a workflow with one drafting model and a verifier, not as multi-agent.
7. **Each attempt records the model that answered.** A run whose drafts came from more than one model cannot be an approved baseline.
8. **Ingestion is a scheduled container job.** EventBridge Scheduler starts one container that runs the `dataops` steps in order: monthly, or on the admin's request. It replaces Airflow on MWAA Serverless. The steps, the staged index and the alias swap stay as in ADR-0012.

```mermaid
stateDiagram-v2
  [*] --> queued: accepted
  queued --> running: claim, attempt + 1
  running --> running: lease expired, new claim, attempt + 1
  running --> terminal: result written if attempt matches
  running --> failed: third attempt lost
  terminal --> [*]: completed, degraded, evidence_missing or failed
  failed --> [*]
```

## What is accepted

- A crash after a paid model call pays for that call again. The retry can produce a different draft; only one is ever committed.
- A crash during evidence collection repeats that collection.

## When to revisit

Add LangGraph checkpoints (the stock saver first) when one of these is measured:

- repeated model calls after crashes exceed 5% of monthly model spend;
- the median run is longer than 10 minutes;
- a run has to wait for a person.

Reconsider an agent split, an MCP gateway or longer-term memory only with a measured need and a new ADR.

## Alternatives considered

| Alternative | Why not |
| --- | --- |
| ADR-0017 as accepted | Its value is demonstrating crash recovery, not the money or time saved. It is the right choice if that demonstration becomes a project goal |
| LangGraph's stock checkpointer, no journal | One more store and a state-compatibility rule across deploys, to save part of a run that takes about a minute |
| Keep in-process background tasks | Loses jobs on restart |
| Airflow on MWAA Serverless | Task-level retries and backfills are not needed for a monthly job over a few filings. It was partly chosen to show the skill (ADR-0012); that reason is given up here |

## Consequences

- Cancelled: S7.3, S7.4, S7.5, S7.6, S7.8 and S11. The remaining parts of S7.5 move into S7.7. S7.9 and S7.10 are deferred to a trigger, S7.11 is merged into S7.7, S7.12 is rescoped.
- `app/execution/`, `app/tools/`, `app/mcp/` and `app/memory/` are not created.
- Suite R6 (resume matrix) is replaced by the retry cases of S7.7.
- Gap G14 closes in S7.7. Gap G15 no longer applies, because there is no checkpointer.
- **Text still to change with this record:** SPEC §§0, 2, 3, 5, 8.1a, 8.1b, 8.7, 8.8, 11.1 (Gate F), 11.3 (S11 stages), 12 and 16; test-plan §20 (retry rows), §22 (reduced) and §23 (retired); `docs/cloud-deployment.md` §§3.1, 5 and 9; `docs/production-scale-architecture.md` §6.1a; `docs/agent-architecture.md` (archived).
