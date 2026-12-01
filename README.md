# Financial Analyst Agent

A single-agent financial research system: give it a stock ticker and it gathers market data, recent news and SEC 10-K filing evidence, then writes an investment memo where every factual sentence cites a numbered source. A verifier then checks the memo claim by claim before it is returned.

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.0+-green.svg)](https://github.com/langchain-ai/langgraph)
[![FastAPI](https://img.shields.io/badge/FastAPI-service-teal.svg)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Built with:** LangGraph · FastAPI · Pydantic v2 · OpenSearch · Cohere Embed v5 fast embeddings on Microsoft Foundry · Amazon Bedrock chat models (Anthropic/OpenAI fallback) · Claude Sonnet 5.5 sentiment and Cohere Rerank v5 on Microsoft Foundry · edgartools · Tavily · yfinance · Prometheus · LangSmith

### What it does

1. **Collects evidence**: recent news (Tavily), a market snapshot (yfinance) and sections of the company's latest 10-K filing (Business, Risk Factors, MD&A, Market Risk) retrieved from a vector store.
2. **Scores sentiment** on the news with Claude Sonnet 5.5 on Microsoft Foundry.
3. **Builds a citation registry**: every source gets a number *before* the model is called, so the model can only cite sources that exist.
4. **Drafts the memo** in seven fixed sections, from executive summary to recommendation.
5. **Verifies the memo**: it extracts factual claims, matches their numbers within a tolerance and checks semantic similarity (≥ 0.45) against the cited evidence. It reports `citation_coverage_rate`, `grounded_claim_rate` and any citations that point to no source.
6. **Serves it all through a FastAPI service** with synchronous and asynchronous endpoints, health checks, statistics and Prometheus metrics.

---

### Measured results

These numbers come from committed artifacts. Each one holds only for the model and inputs listed next to it.

| Measurement | Result | Setup | Source |
|---|---|---|---|
| Grounded-claim rate (heuristic check, not validated: see the agreement row) | **0.935 ± 0.045** | 30 memos (two replay runs of AAPL, MSFT, NVDA × 5), frozen evidence release `alpha-evidence:0.1.0`, `deepseek.v3.2` at temperature 0.3, commit `89265b8` | [`quality_baselines/alpha-quality-baseline__0.1.0.json`](artifacts/dataops/quality_baselines/alpha-quality-baseline__0.1.0.json) |
| Citation coverage | **0.923 ± 0.047** | same run | same file |
| Grounding check agreement (S6.3) | supported rate: heuristic **0.91**, Opus 4.6 judge **0.80**, owner **0.81**; Cohen's κ heuristic↔judge **0.24**, judge↔owner **0.96**, heuristic↔owner **0.20**. The heuristic rate is not validated (κ against both the judge and the owner is far below 0.85). The judge's 0.96 is **in-sample**: its prompt was revised after reading these 60 claims, where the first prompt reached only κ 0.22 (commit `1bfc587`), so it is not yet a clean adoption | 60 cited claims of approved baseline `20261119T041339Z-6f93b18-460d`, 30 the heuristic passes (of 350) and 30 it fails (of 36), rates and κ stratum-weighted to the 386-claim population; the owner rejected 5/30 heuristic-passed and 14/30 heuristic-failed claims; judge `claude-opus-4-6` on Foundry at temperature 0, prompt sha256 `7b7b5750…`, commit `cb0c4b9` | [`evaluation/results/s6_3_agreement_report.json`](evaluation/results/s6_3_agreement_report.json) |
| End-to-end latency (warm, sequential) | p50 **32.6 s**, p95 **37.7 s** | 12 warm runs, Ollama `minimax-m3:cloud`, commit `2a47dd1` | [`evaluation/archive/latency_res/`](evaluation/archive/latency_res/) |

### Reproduce the evaluations

```bash
# Memo quality against the frozen evidence release (no live data sources)
uv run python -m evaluation.quality_baseline --evidence-release alpha-evidence:0.1.0

# Sequential latency baseline
uv run python -m evaluation.latency_baseline --tickers AAPL MSFT NVDA --repeats 5

# Run every retrieval method on the shared benchmark, then compare two result files case by case
uv run python -m evaluation.run_shared_retrieval_benchmark --dry-run
uv run python evaluation/compare_retrieval_results.py <baseline.json> <candidate.json> --strict-case-ids
```

Comparisons change one thing at a time: the same fixture, and either the backend or the method, never both. The methodology is in [`docs/retrieval-benchmark.md`](docs/retrieval-benchmark.md).

---

## Architecture

### Cloud architecture: AWS serving, Azure model fallback

One AWS region serves every request and holds all state, and nothing runs while the system is idle. Azure is the model plane only, so every cross-cloud call is a stateless model request. The topology, request path, crash-resume flow and degradation ladders are drawn as Mermaid figures in [`docs/cloud-deployment.md`](docs/cloud-deployment.md) §§2–5.

- **Demo tier, scale-to-zero on AWS `us-east-1`:** a Cloudflare Worker signs requests to Lambda functions (web BFF, API, worker) with response streaming; DynamoDB holds jobs, fenced attempts, events and caches; SQS (fed by DynamoDB Streams) queues work; S3 holds evidence. Visitors get a Turnstile-gated guest mode; Cognito is for the admin.
- **Production scale tier:** ECS Fargate async workers, Aurora PostgreSQL with a `SKIP LOCKED` queue and an outbox to SQS, Valkey and an ALB, each adopted on a measured trigger. [`docs/production-scale-architecture.md`](docs/production-scale-architecture.md) answers "how would you productionize this?" end to end.
- **Model plane across two clouds:** drafting tries Microsoft Foundry DeepSeek-V4-Flash first, then Bedrock `deepseek.v3.2` (ADR-0009 amendment 2026-10-17); the evaluation judge runs Claude Opus 4.6 at temperature 0 on Foundry, then on Bedrock (ADR-0009 amendment 2026-11-15). Embedding arms are chosen by the CM-5 bake-off (ADR-0016).
- **Search:** OpenSearch is the only vector store (ADR-0016, 2026-10-23): a local container for development and tests, Amazon OpenSearch Serverless in the cloud, woken by a landing-page warm-up and capped at 45 awake minutes a day as an abuse guard. Qdrant and Chroma are retired and removed in CM-7.
- **Cloud-neutral services:** Grafana Cloud and LangSmith for observability, GitHub Actions for an eval-gated deploy.
- **Ingestion:** Airflow 3 on MWAA Serverless, monthly or on demand, promoting a new index release by alias swap only after validation.
- **Cost and teardown:** about $4/month projected, with guest quotas, reserved concurrency and an AWS Budgets kill switch at $100/month; Terraform builds and removes the whole stack.

The decisions behind this design are recorded in [ADR-0006](docs/adr/ADR-0006-production-cloud-deployment.md), ADR-0010 to ADR-0013, [ADR-0014](docs/adr/ADR-0014-opensearch-serverless-vector-store.md) (vector store), [ADR-0015](docs/adr/ADR-0015-scale-to-zero-serverless-deployment.md) (scale-to-zero runtime), [ADR-0016](docs/adr/ADR-0016-cloud-data-and-model-plane-migration.md) (cloud data and model plane first) and [ADR-0017](docs/adr/ADR-0017-agent-topology-and-execution-memory.md) (three agents, execution memory and crash resume). [`docs/cloud-deployment.md`](docs/cloud-deployment.md) has the decision index, request path, degradation ladders, cost model and the region-loss analysis; [`docs/production-scale-architecture.md`](docs/production-scale-architecture.md) draws the scale tier in Mermaid. The earlier Excalidraw renders of both tiers were retired on 2026-10-31 because they predate ADR-0017; they remain in git history before commit `3b7b379`.

### Agent workflow (current code)

Drawn from `create_agent()` in [`app/agents/graph.py`](app/agents/graph.py). The three evidence nodes run in parallel and join before sentiment. A node that fails records an error and leaves its data empty, and the memo states which data was unavailable. The request's `include_*` options are handled inside the nodes.

```mermaid
flowchart TD
    S([START]) --> N[research_news<br/>Tavily news]
    S --> K[fetch_stock<br/>yfinance snapshot]
    S --> F[retrieve_filings<br/>10-K sections from vector store]
    N --> A[analyze_sentiment<br/>Foundry Claude]
    K --> A
    F --> A
    A --> D[draft_memo<br/>citation registry + LLM]
    D --> V[verify_memo<br/>claim-level grounding check]
    V --> E([END])
```

### Agent topology: accepted baseline (ADR-0017) and proposed revision (ADR-0018)

**Accepted, not built yet:** [ADR-0017](docs/adr/ADR-0017-agent-topology-and-execution-memory.md) (2026-10-31) splits the graph above into three agents (Researcher, Analyst, Reviewer) inside one run, with three-tier execution memory (T1 working, T2 fenced checkpoints, effect journal and handoff envelopes, T3 snapshots, index and caches) so a crashed run resumes at the failed agent without repeating paid model calls. It lands in sprints S6.4, S7.3–S7.8, S7.10 and S7.12; its oracle is test-plan §22.

**Proposed, not accepted:** [`docs/agent-architecture.md`](docs/agent-architecture.md) and [ADR-0018](docs/adr/ADR-0018-agent-architecture-revision.md) (2026-11-01, first numbered "ADR-0016") refine that baseline: the Researcher splits into `market`, `news` and `filings` specialists under a deterministic supervisor, a tool gateway fronts in-process tools and allowlisted MCP servers, nine fingerprinted cache stages cut model and tool calls, and a paired-eval Gate F decides adoption. Its per-customer episodic memory conflicts with ADR-0017's owner decision against episodic memory and stays conditional until the owner rules. Its oracle is test-plan §23.

The accepted ADR-0017 design is drawn in [`hld.svg`](docs/svg/adr-0017/hld.svg) (demo tier with three agents and T1–T3), [`critical-flow.svg`](docs/svg/adr-0017/critical-flow.svg) (the Analyst crashes after the model answers; attempt 2 resumes at the Analyst) and [`lld.svg`](docs/svg/adr-0017/lld.svg) (execution-memory contracts and fenced writes). The diagrams below draw the ADR-0018 proposal instead: five specialists and an episodic memory store that ADR-0017 does not have.

![Accepted ADR-0017 design: demo tier with Researcher, Analyst and Reviewer agents and three-tier memory](docs/svg/adr-0017/hld.svg)

![ADR-0018 proposal: five specialists under a deterministic supervisor, with the tool gateway, MCP servers, memory store and staged caches](docs/png/agents/hld.png)

| Diagram | Image | SVG | Interactive | Editable source |
|---|---|---|---|---|
| Agent HLD | [`hld.png`](docs/png/agents/hld.png) | [`hld.svg`](docs/svg/agents/hld.svg) | [`hld.html`](docs/System-design/agents/hld.html) | [`hld.archify.json`](docs/System-design/agents/hld.archify.json) |
| Critical flow, with attempt 2 after a crash | [`critical-flow.png`](docs/png/agents/critical-flow.png) | [`critical-flow.svg`](docs/svg/agents/critical-flow.svg) | [`critical-flow.html`](docs/System-design/agents/critical-flow.html) | [`critical-flow.archify.json`](docs/System-design/agents/critical-flow.archify.json) |
| LLD: specialist protocol, gateway, memory contracts | [`lld.png`](docs/png/agents/lld.png) | [`lld.svg`](docs/svg/agents/lld.svg) | [`lld.html`](docs/System-design/agents/lld.html) | [`lld.archify.json`](docs/System-design/agents/lld.archify.json) |
| Analysis job lifecycle | [`run-lifecycle.png`](docs/png/agents/run-lifecycle.png) | [`run-lifecycle.svg`](docs/svg/agents/run-lifecycle.svg) | [`run-lifecycle.html`](docs/System-design/agents/run-lifecycle.html) | [`run-lifecycle.archify.json`](docs/System-design/agents/run-lifecycle.archify.json) |
| Memory tiers and cache stages | [`memory-cache-dataflow.png`](docs/png/agents/memory-cache-dataflow.png) | [`memory-cache-dataflow.svg`](docs/svg/agents/memory-cache-dataflow.svg) | [`memory-cache-dataflow.html`](docs/System-design/agents/memory-cache-dataflow.html) | [`memory-cache-dataflow.archify.json`](docs/System-design/agents/memory-cache-dataflow.archify.json) |
| MCP tool plane and trust boundary | [`mcp-tool-plane.png`](docs/png/agents/mcp-tool-plane.png) | [`mcp-tool-plane.svg`](docs/svg/agents/mcp-tool-plane.svg) | [`mcp-tool-plane.html`](docs/System-design/agents/mcp-tool-plane.html) | [`mcp-tool-plane.archify.json`](docs/System-design/agents/mcp-tool-plane.archify.json) |

### Component diagrams

<details>
<summary><b>Evidence pipeline</b>: how filings, news and market data become citable evidence packets</summary>

![Evidence pipeline](assets/images/evidence-pipeline.png)
</details>

<details>
<summary><b>Retriever architecture</b>: section-aware, hybrid and reranked retrieval behind one store interface</summary>

![Retriever architecture](assets/images/retriever-arch.png)
</details>

<details>
<summary><b>Memo generation</b>: evidence sources merged into a cited memo</summary>

![Memo generation](assets/images/memo-generation.png)
</details>

<details>
<summary><b>Verification flow</b>: claim extraction, number matching and semantic grounding</summary>

![Verification flow](assets/images/verification-flow.png)
</details>

<details>
<summary><b>Evaluation architecture</b>: retrieval benchmarks, quality baselines and LLM-judge metrics</summary>

![Evaluation architecture](assets/images/evaluation-arch.png)
</details>

<details>
<summary><b>Low-level architecture</b></summary>

![Low-level architecture](assets/images/low-level-architect-diagram.png)
</details>

---

## Installation Instructions

### Prerequisites

| Requirement | Needed for |
|---|---|
| Python 3.12 and [`uv`](https://docs.astral.sh/uv/) | everything |
| A Microsoft Foundry resource with a `cohere-embed-v5-fast` deployment (`AZURE_OPENAI_ENDPOINT`, `AZURE_API_KEY`) | embeddings for ingestion and retrieval (20 requests and 20,000 tokens per minute per deployment) |
| AWS credentials with Amazon Bedrock access | the primary chat model (`AWS_BEDROCK_MODEL`) |
| Docker | the local OpenSearch container, and the optional API + OpenSearch + Prometheus + Grafana stack |
| Tavily API key | news search |
| An SEC contact string (`Name email@example.com`) | SEC EDGAR access |

The offline unit tests need none of the external services.

### 1. Clone and install

```bash
git clone https://github.com/nilesh-auradkar05/Financial-Analyst-Agent.git
cd Financial-Analyst-Agent
uv python install 3.12
uv sync --python 3.12
```

### 2. Configure the environment

Create a `.env` file in the repository root. Settings are read by [`app/config.py`](app/config.py).

```bash
# Primary chat model: Bedrock
AWS_BEDROCK_MODEL=global.anthropic.claude-sonnet-4-6
AWS_REGION=us-east-1
AWS_BEARER_TOKEN_BEDROCK=

# Personal fallbacks: Claude, then OpenAI; each is used only when its key is set
CLAUDE_LLM_MODEL=claude-sonnet-4-5
ANTHROPIC_API_KEY=
OPENAI_LLM_MODEL=gpt-4.1
OPENAI_API_KEY=
LLM_THINKING_MODE=off            # off | enabled | adaptive

# Azure fallback (reserved; not invoked until S7-AZURE-FALLBACK)
AZURE_FOUNDRY_MODEL=

# Embedding arm (default foundry_cohere / cohere-embed-v5-fast / 1024; uses AZURE_OPENAI_ENDPOINT + AZURE_API_KEY)
EMBEDDING_PROVIDER=foundry_cohere   # or bedrock | azure_openai (these two need MODEL and DIMENSIONS)
EMBEDDING_MODEL=                    # e.g. cohere.embed-v4:0, amazon.titan-embed-text-v2:0, embed-3-small
EMBEDDING_DIMENSIONS=               # 1024 for every cloud arm
EMBEDDING_INPUT_TOKEN_LIMIT=        # model input token limit (default 128000; required for bedrock | azure_openai)

# Vector store
OPENSEARCH_URL=http://localhost:19200   # local OpenSearch container; omit for the full Docker stack

# Evidence sources
TAVILY_API_KEY=tvly-...
SEC_USER_AGENT="Your Name your-email@example.com"
EDGAR_IDENTITY="Your Name your-email@example.com"

# Optional tracing
LANGSMITH_API_KEY=
```

Set `AWS_BEARER_TOKEN_BEDROCK` for Bedrock API-key authentication (`AWS_BEARER_TOKEN` is an alias), or use the standard AWS credential chain. `CLAUDE_LLM_MODEL` and `OPENAI_LLM_MODEL` select the personal Anthropic and OpenAI fallback models; a fallback whose key is missing is skipped. Each provider attempt is bounded by `LLM_REQUEST_TIMEOUT_SECONDS`. Native traces identify actual attempted models.

There is no provider selector: `AWS_BEDROCK_MODEL` is the only Bedrock model variable; embeddings come from the `EMBEDDING_*` arm (default Cohere Embed v5 fast on Foundry). Each arm has its own index, so switching arms, or upgrading from the old Qwen3 default, re-ingests a ticker on its first analysis. Azure variables (`AZURE_API_KEY`, `AZURE_PROJECT_ENDPOINT`, `AZURE_OPENAI_ENDPOINT`, `AZURE_FOUNDRY_MODEL`) are preserved in Compose, but Azure invocation is deferred to S7-AZURE-FALLBACK. Do not commit `.env`.

Apply code/config changes with `docker compose up -d --build --no-deps api` once active jobs finish. Editing `.env` alone does not update an existing container. Missing filings return a specific ingestion error; analysis can still return available news, prices, sentiment and a memo stating **SEC Filings: Not Available**, with terminal status `evidence_missing`.

For Sonnet 5.5 through Bedrock Converse in `us-east-1`, AWS documents the global inference profile `global.anthropic.claude-sonnet-5-5`; set that explicitly when using global routing. See the [AWS model card](https://docs.aws.amazon.com/us_en/bedrock/latest/userguide/model-card-anthropic-claude-sonnet-5-5.html). Sonnet 5 models use adaptive thinking and do not accept non-default sampling temperatures; the factory omits temperature for them.

The frontend no longer holds `API_KEY`. A visitor passes a Cloudflare Turnstile challenge, the frontend server seals a 24-hour guest session in an HttpOnly cookie and calls the API with a 15-minute ES256 guest token minted from it (ADR-0010); the browser never sees a token. Generate the guest signing key pair and the two secrets once:

```bash
openssl ecparam -name prime256v1 -genkey -noout | openssl pkcs8 -topk8 -nocrypt -out guest-private.pem
openssl ec -in guest-private.pem -pubout -out guest-public.pem
openssl rand -base64 32          # SESSION_SECRET
openssl rand -base64 32          # GUEST_IP_SALT
```

Put the private key in `GUEST_SIGNING_KEY` as a double-quoted value with `\n` for line breaks, and register the public key with the API in `JWT_ISSUERS`, a JSON list whose `issuer` and `audience` equal the frontend's `GUEST_ISSUER` and `GUEST_AUDIENCE`: `[{"issuer": "https://alpha.example/guest", "audience": "alpha-api", "public_key_pem": "<contents of guest-public.pem>"}]`. Keep both PEM files out of the repository. `TURNSTILE_SECRET_KEY` and `NEXT_PUBLIC_TURNSTILE_SITE_KEY` default to Cloudflare's always-pass test keys for local development; set real keys for any deployment.

### 3. Start the local services

```bash
docker compose -p financial-analyst-opensearch-test -f docker-compose.opensearch.yml up -d --wait   # OpenSearch on 127.0.0.1:19200, own volume
```

This container serves the test suite (`tests/rag`) and a host-run API (`OPENSEARCH_URL=http://localhost:19200`); the full Compose stack runs its own `opensearch` service with no host port. OpenSearch is the only vector store: Qdrant and Chroma were removed in CM-7 (ADR-0016). See [docs/docker-setup.md](docs/docker-setup.md).

### 4. Check the install

```bash
uv run pytest tests/unit -q
```

The full setup and test walkthrough, including troubleshooting, is in [`docs/setup-and-test.md`](docs/setup-and-test.md).

---

## Usage

### Run the API

```bash
make serve          # uv run uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
make serve-prod     # 4 workers, no reload
```

Interactive API docs: <http://localhost:8000/docs>
Web UI (Compose): <http://localhost:3001>

To run the API with Prometheus (`:9090`) and Grafana (`:3000`) in Docker instead. The stack refuses to start unless `API_KEY`, `SEC_USER_AGENT` and `GRAFANA_ADMIN_PASSWORD` are set in `.env`, and every port is bound to `127.0.0.1`:

```bash
make docker-up
make docker-logs
make docker-down
```

### Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | Service info |
| `GET` | `/health` | Component health |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/stats` | Vector-store and run-store statistics |
| `POST` | `/ingest` | Ingest a company's SEC filing |
| `GET` | `/ingest/{ticker}` | Check whether a ticker is indexed |
| `POST` | `/analyze` | Run an analysis and wait for the memo |
| `POST` | `/analyze/async` | Start an analysis job; returns a `job_id` |
| `GET` | `/jobs` | List recent runs, newest first (`limit` 1–100, default 20) |
| `GET` | `/jobs/{job_id}` | Poll a job's status and result |

### Typical flow

1. **Ingest** the ticker's 10-K once (optional). If you skip it, the first analysis of a ticker with nothing indexed ingests the latest 10-K itself, which makes that first run slower.
2. **Analyze** the ticker, either synchronously or as a job.
3. Read the `verification` block in the response to see how well the memo is grounded.

**Analysis request options** (`POST /analyze`, `POST /analyze/async`):

| Field | Default | Meaning |
|---|---|---|
| `ticker` | required | 1–10 characters, e.g. `AAPL` |
| `company_name` | looked up | Optional override |
| `include_filing_analysis` | `true` | Use SEC filing evidence |
| `include_news_sentiment` | `true` | Score news sentiment (Foundry Claude) |
| `max_news_articles` | `10` | 1–50 |

**Ingestion request options** (`POST /ingest`): `ticker` (required), `filing_type` (default `10-K`), `force_refresh` (default `false`).

### Developer commands

```bash
make test           # full test suite
make lint           # ruff
make typecheck      # mypy
make smoke-test     # live end-to-end pipeline for AAPL (needs all services)
```

---

## Examples / Demos

Every route except `/` and `/health` requires the shared key from `API_KEY` in `.env`, sent as a bearer token (`X-API-Key: <key>` is accepted as well). A missing or wrong key returns `401`; if the server has no `API_KEY` set, protected routes return `503`.

```bash
export API_KEY=<the API_KEY value from .env>
```

### Ingest, then analyze

```bash
curl -X POST http://localhost:8000/ingest \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AAPL"}'

curl http://localhost:8000/ingest/AAPL \
  -H "Authorization: Bearer $API_KEY"

curl -X POST http://localhost:8000/analyze \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"ticker": "AAPL", "max_news_articles": 5}'
```

### Run it as a background job

```bash
curl -X POST http://localhost:8000/analyze/async \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"ticker": "MSFT", "include_news_sentiment": false}'

curl http://localhost:8000/jobs/<job_id> \
  -H "Authorization: Bearer $API_KEY"

# Recent runs, newest first
curl "http://localhost:8000/jobs?limit=20" \
  -H "Authorization: Bearer $API_KEY"
```

### Health, stats and metrics

```bash
curl http://localhost:8000/health

curl http://localhost:8000/stats \
  -H "Authorization: Bearer $API_KEY"

curl http://localhost:8000/metrics \
  -H "Authorization: Bearer $API_KEY"
```

### Response shape

The response is abridged below; the values are placeholders, not real output. The full schema is `AnalysisResponse` in [`app/models.py`](app/models.py).

```json
{
  "ticker": "AAPL",
  "company_name": "Apple Inc.",
  "status": "completed",
  "executive_summary": "…",
  "investment_memo": "## Executive Summary\n… [1][4] …",
  "stock_data": { "current_price": 0.0, "pe_ratio": 0.0, "sector": "…" },
  "sentiment": { "overall_sentiment": "…", "positive_count": 0, "negative_count": 0 },
  "citations": [
    { "index": 1, "source_type": "sec_filing", "title": "…", "url": "…", "date": "…" }
  ],
  "verification": {
    "passed": true,
    "total_claims": 0,
    "citation_coverage_rate": 0.0,
    "grounded_claim_rate": 0.0,
    "orphan_citations": []
  },
  "errors": [],
  "execution_time_ms": 0.0
}
```

---

## License

Released under the [MIT License](LICENSE). Copyright (c) 2025 Nilesh Auradkar.

---

## Contributors and contacts

**Nilesh Auradkar**, author and maintainer
- GitHub: [@nilesh-auradkar05](https://github.com/nilesh-auradkar05)
- Email: nilesh.auradkar14@gmail.com
