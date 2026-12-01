"""Trace: docs/test-plan.md §3 (INGEST-CAP, owner 2026-12-01): Section cap, Section cap is visible,
Original 10-K only; ADR-0004 update note 2026-12-01; SPEC §9.

One cap, in the chunk builder: a section is cut only above floor(95% of EMBEDDING_INPUT_TOKEN_LIMIT)
tokens at 4 characters per token. Both parsers return whole sections. Every expected value below is
computed from the section text and the limit under test, never typed in.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from loguru import logger

import app.components.retrieval.ingestion as ingestion
import app.main as api
from app.config import Settings, settings
from app.observability.langsmith import trace_boundary
from app.services.tools import edgartools_sec_extractor as extractor
from app.services.tools import sec_filings_tool
from tests.embedding_arms import (
    ALL_DUMMY_SECRETS,
    ARMS,
    AZURE_API_KEY,
    Arm,
    isolate_environment,
)
from tests.test_request_tracing import offline, traced  # noqa: F401

SENTINEL = "Quokkas negotiate zanzibar tariffs quietly"
ACCESSION = "0000320193-26-000001"
SECTION_NAMES = {
    "business": "Business",
    "risk_factors": "Item 1A. Risk Factors",
    "md&a": "Management's Discussion and Analysis",
    "market_risk": "Item 7A Quantitative and Qualitative Disclosures About Market Risk",
}


def cap_tokens(limit: int) -> int:
    return limit * 95 // 100


def cap_chars(limit: int) -> int:
    return cap_tokens(limit) * 4


def words(count_chars: int, tag: str = "w") -> list[str]:
    """Unique numbered words that together span at least `count_chars` characters."""
    out: list[str] = []
    length = 0
    while length <= count_chars:
        out.append(f"{tag}{len(out):06d}")
        length += len(out[-1]) + 1
    return out


def section_text(chars: int, tag: str = "w", prefix: str = "") -> str:
    """Single-spaced text of exactly `chars` characters with no leading or trailing space."""
    text = " ".join([prefix, *words(chars, tag)] if prefix else words(chars, tag))[:chars]
    return text[:-1] + "x" if text.endswith(" ") else text


def make_filing(sections: dict[str, str]) -> Any:
    return SimpleNamespace(
        metadata=SimpleNamespace(
            ticker="AAPL",
            filing_type="10-K",
            filing_date="2026-09-26",
            company_name="Apple Inc.",
            accession_number=ACCESSION,
            source_url="https://www.sec.gov/Archives/example",
        ),
        sections={
            SECTION_NAMES[key]: SimpleNamespace(content=text) for key, text in sections.items()
        },
    )


def set_limit(monkeypatch: pytest.MonkeyPatch, limit: int) -> None:
    monkeypatch.setattr(settings.embedding, "input_token_limit", limit)


def documents_of(result: Any, key: str) -> list[Any]:
    docs = [doc for doc in result.documents if doc.metadata["section_key"] == key]
    return sorted(docs, key=lambda doc: doc.metadata["chunk_index"])


def tail(text: str) -> str:
    return text.rstrip()[-24:]


class StubVectorStore:
    def __init__(self) -> None:
        self.documents: list[Any] = []

    def add_documents(self, documents: list[Any]) -> int:
        self.documents.extend(documents)
        return len(documents)

    def delete_by_ticker(self, ticker: str) -> int:
        return 0

    def count_documents(self, filters: Any = None) -> int:
        return len(self.documents)

    def get_stats(self) -> dict[str, int]:
        return {"document_count": len(self.documents)}


def expected_caps(sections: dict[str, str], limit: int) -> list[dict[str, Any]]:
    return [
        {
            "section_key": key,
            "chars": len(text),
            "estimated_tokens": -(-len(text) // 4),
            "cap_tokens": cap_tokens(limit),
            "kept_chars": min(len(text), cap_chars(limit)),
            "capped": len(text) > cap_chars(limit),
        }
        for key, text in sections.items()
    ]


# --- settings --------------------------------------------------------------------------------


def test_input_token_limit_defaults_to_128000(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """test-plan §3: Section cap (the limit is 128,000 by default)."""
    isolate_environment(monkeypatch, tmp_path)

    assert Settings().embedding.input_token_limit == 128_000


@pytest.mark.parametrize("arm", ARMS, ids=lambda arm: arm.name)
def test_input_token_limit_is_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, arm: Arm
) -> None:
    """test-plan §3: Section cap (the limit is `EMBEDDING_INPUT_TOKEN_LIMIT`, for every arm)."""
    env = {
        **arm.env,
        **ALL_DUMMY_SECRETS,
        "AZURE_API_KEY": AZURE_API_KEY,
        "AZURE_OPENAI_ENDPOINT": "https://embed-test.openai.azure.com",
        "EMBEDDING_INPUT_TOKEN_LIMIT": "4096",
    }
    isolate_environment(monkeypatch, tmp_path, env)

    assert Settings().embedding.input_token_limit == 4096


# --- the cap ---------------------------------------------------------------------------------


@pytest.mark.parametrize("limit", [1000, 1010, 1019, 8192, 128_000])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_a_section_is_cut_only_above_95_percent_of_the_limit(
    monkeypatch: pytest.MonkeyPatch, limit: int, delta: int
) -> None:
    """test-plan §3: Section cap (cut only above floor(95% of the limit) tokens at 4 characters per
    token; at or below, all its text is chunked)."""
    set_limit(monkeypatch, limit)
    text = section_text(cap_chars(limit) + delta)

    result = ingestion.build_index_documents(make_filing({"business": text}))

    kept = text[: cap_chars(limit)]
    docs = documents_of(result, "business")
    assert docs[-1].text.rstrip().endswith(tail(kept))
    assert all(len(doc.text) <= 1000 for doc in docs)
    if delta > 0:
        assert tail(text) != tail(kept)
        assert not docs[-1].text.rstrip().endswith(tail(text))


@pytest.mark.parametrize("chars", [50_001, 120_000, 195_513])
def test_a_section_over_50000_characters_is_chunked_to_its_end_under_the_default_limit(
    monkeypatch: pytest.MonkeyPatch, chars: int
) -> None:
    """test-plan §3: Section cap (the parsers' 50,000-character cut is gone; the default cap is
    486,400 characters)."""
    set_limit(monkeypatch, 128_000)
    text = section_text(chars)

    result = ingestion.build_index_documents(make_filing({"risk_factors": text}))

    docs = documents_of(result, "risk_factors")
    assert docs[-1].text.rstrip().endswith(tail(text))
    assert len(docs) * 1000 >= chars


def test_each_section_is_judged_separately(monkeypatch: pytest.MonkeyPatch) -> None:
    """test-plan §3: Section cap (a cut section does not shorten its neighbours)."""
    set_limit(monkeypatch, 1000)
    sections = {
        "business": section_text(2000, "b"),
        "risk_factors": section_text(cap_chars(1000) + 1, "r"),
        "md&a": section_text(cap_chars(1000), "m"),
        "market_risk": section_text(9000, "k"),
    }

    result = ingestion.build_index_documents(make_filing(sections))

    for key, text in sections.items():
        kept = text[: cap_chars(1000)]
        assert documents_of(result, key)[-1].text.rstrip().endswith(tail(kept)), key


# --- parsers return whole sections -----------------------------------------------------------

HEADINGS = [
    ("1", "Business"),
    ("1A", "Risk Factors"),
    ("1B", "Unresolved Staff Comments"),
    ("7", "Management's Discussion and Analysis of Financial Condition and Results of Operations"),
    ("7A", "Quantitative and Qualitative Disclosures About Market Risk"),
    ("8", "Financial Statements and Supplementary Data"),
]
ITEM_TAGS = {"1": "b", "1A": "r", "7": "m", "7A": "k"}
PARSED_NAMES = {
    "1": "Business",
    "1A": "Risk Factors",
    "7": "MD&A",
    "7A": "Market Risk",
}


def item_text(item: str, chars: int) -> str:
    return " ".join(words(chars, ITEM_TAGS.get(item, "z")))


class FakeTenK:
    """A TenK: `tenk["Item 1A"]` is the item's text, or None when the item is absent."""

    def __init__(self, items: dict[str, str]) -> None:
        self.items = items

    def __getitem__(self, name: str) -> str | None:
        return self.items.get(name)


class FakeEdgarFiling:
    def __init__(
        self,
        form: str,
        accession_no: str,
        filing_date: str,
        items: dict[str, str],
        markdown: str = "",
    ) -> None:
        self.form = form
        self.cik = "320193"
        self.accession_no = accession_no
        self.primary_document = "aapl.htm"
        self.company = "Apple Inc."
        self.filing_date = filing_date
        self.period_of_report = filing_date
        self.items = items
        self.markdown_text = markdown

    def obj(self) -> FakeTenK:
        return FakeTenK(self.items)

    def markdown(self) -> str:
        return self.markdown_text


class FakeEdgarFilings:
    def __init__(self, filings: list[FakeEdgarFiling]) -> None:
        self.ordered = sorted(filings, key=lambda filing: filing.filing_date, reverse=True)

    def latest(self) -> FakeEdgarFiling | None:
        return self.ordered[0] if self.ordered else None

    def __len__(self) -> int:
        return len(self.ordered)


def use_edgar_catalog(monkeypatch: pytest.MonkeyPatch, catalog: list[FakeEdgarFiling]) -> None:
    """edgartools' Company: form "10-K" also matches "10-K/A" unless amendments=False."""

    class FakeCompany:
        def __init__(self, ticker: str) -> None:
            self.ticker = ticker

        def get_filings(self, form: str, amendments: bool = True) -> FakeEdgarFilings:
            wanted = {form, f"{form}/A"} if amendments else {form}
            return FakeEdgarFilings([filing for filing in catalog if filing.form in wanted])

    monkeypatch.setattr(extractor, "_configure_identity", lambda identity: FakeCompany)


def markdown_of(texts: dict[str, str]) -> str:
    body = "\n".join(
        f"## Item {item}. {title}\n\n{texts.get(item, 'filler')}\n" for item, title in HEADINGS
    )
    return f"# Apple Inc. annual report\n\nCover page.\n\n{body}"


@pytest.mark.parametrize("chars", [50_001, 120_000])
@pytest.mark.parametrize("route", ["direct", "markdown"])
def test_the_edgartools_parser_returns_sections_longer_than_50000_characters_whole(
    monkeypatch: pytest.MonkeyPatch, route: str, chars: int
) -> None:
    """test-plan §3: Section cap (whichever parser produced it; the parser no longer cuts), from
    direct item access and from the Markdown fallback."""
    texts = {item: item_text(item, chars) for item in ITEM_TAGS}
    if route == "direct":
        filing = FakeEdgarFiling("10-K", ACCESSION, "2026-09-26", texts)
    else:
        filing = FakeEdgarFiling("10-K", ACCESSION, "2026-09-26", {}, markdown_of(texts))
    use_edgar_catalog(monkeypatch, [filing])

    payload = extractor.extract_latest_10k_with_edgartools("AAPL")

    assert payload.accession_number == ACCESSION
    assert set(payload.sections) == set(PARSED_NAMES.values())
    for item, name in PARSED_NAMES.items():
        content = payload.sections[name].content
        assert len(content) > 50_000, name
        assert content.rstrip().endswith(texts[item].rsplit(" ", 1)[1]), name


def full_items(tag_suffix: str) -> dict[str, str]:
    return {item: f"{tag_suffix} " + item_text(item, 5000) for item in ITEM_TAGS}


@pytest.mark.parametrize("amendment_is_newer", [True, False])
def test_the_original_10k_is_ingested_over_a_10k_a(
    monkeypatch: pytest.MonkeyPatch, amendment_is_newer: bool
) -> None:
    """test-plan §3: Original 10-K only (a 10-K/A newer than the original 10-K does not replace it)."""
    original = FakeEdgarFiling("10-K", ACCESSION, "2026-09-26", full_items("original"))
    amendment = FakeEdgarFiling(
        "10-K/A",
        "0000320193-26-000021",
        "2026-11-20" if amendment_is_newer else "2026-08-01",
        {"7": "amended " + item_text("7", 5000)},
    )
    use_edgar_catalog(monkeypatch, [amendment, original])

    payload = extractor.extract_latest_10k_with_edgartools("AAPL")

    assert payload.accession_number == ACCESSION
    assert set(payload.sections) == set(PARSED_NAMES.values())
    assert all(section.content.startswith("original ") for section in payload.sections.values())


def test_a_ticker_with_only_a_10k_a_has_no_filing_to_ingest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """test-plan §3: Original 10-K only (an amendment alone is not ingested)."""
    amendment = FakeEdgarFiling(
        "10-K/A", "0000320193-26-000021", "2026-11-20", {"7": item_text("7", 5000)}
    )
    use_edgar_catalog(monkeypatch, [amendment])

    with pytest.raises(ValueError):
        extractor.extract_latest_10k_with_edgartools("AAPL")


@pytest.mark.parametrize("chars", [50_001, 120_000])
@pytest.mark.asyncio
async def test_the_sec_client_parser_returns_sections_longer_than_50000_characters_whole(
    monkeypatch: pytest.MonkeyPatch, chars: int
) -> None:
    """test-plan §3: Section cap (whichever parser produced it): the HTML fallback parser keeps
    every character of a long section."""
    texts = {item: item_text(item, chars) for item in ITEM_TAGS}
    html = (
        "<html><body><p>Cover page</p>"
        + "".join(
            f"<h2>Item {item}. {title}</h2><p>{texts.get(item, 'filler')}</p>"
            for item, title in HEADINGS
        )
        + "</body></html>"
    )
    requested: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(200, text=html, headers={"content-type": "text/html"})

    client_type = httpx.AsyncClient
    monkeypatch.setattr(
        sec_filings_tool.httpx,
        "AsyncClient",
        lambda *args, **kwargs: client_type(
            *args, transport=httpx.MockTransport(respond), **kwargs
        ),
    )
    metadata = sec_filings_tool.FilingMetaData(
        cik="0000320193",
        accession_number=ACCESSION,
        filing_type="10-K",
        filing_date="2026-09-26",
        primary_document="aapl.htm",
        ticker="AAPL",
    )

    async with sec_filings_tool.SECClient() as client:
        filing = await client.download_filing(metadata)

    assert requested == [metadata.filing_url]
    assert set(filing.sections) == set(PARSED_NAMES.values())
    for item, name in PARSED_NAMES.items():
        content = filing.sections[name].content
        assert len(content) > 50_000, name
        assert content.rstrip().endswith(texts[item].rsplit(" ", 1)[1]), name


# --- the cap is visible ----------------------------------------------------------------------


@pytest.fixture
def collector(request: pytest.FixtureRequest) -> Any:
    """The offline LangSmith collector of tests/test_request_tracing.py, tracing switched on."""
    return request.getfixturevalue("traced")


@pytest.fixture
def log_records() -> Iterator[list[tuple[str, str]]]:
    records: list[tuple[str, str]] = []
    sink = logger.add(
        lambda message: records.append((message.record["level"].name, message.record["message"])),
        level="DEBUG",
        format="{message}",
    )
    yield records
    logger.remove(sink)


MIXED_LIMIT = 1000


def mixed_sections(prefix: str = "") -> dict[str, str]:
    """Whole, cut by one character, exactly at the cap, and far above it."""
    cap = cap_chars(MIXED_LIMIT)
    return {
        "business": section_text(2000, "b", prefix),
        "risk_factors": section_text(cap + 1, "r", prefix),
        "md&a": section_text(cap, "m", prefix),
        "market_risk": section_text(9000, "k", prefix),
    }


def ingest(monkeypatch: pytest.MonkeyPatch, sections: dict[str, str]) -> StubVectorStore:
    set_limit(monkeypatch, MIXED_LIMIT)
    store = StubVectorStore()
    monkeypatch.setattr(ingestion, "get_vector_store", lambda: store)
    ingestion.ingest_filing(make_filing(sections), replace_existing=True)
    return store


def number(value: int) -> str:
    return rf"(?<![\d,.]){value}(?![\d,])"


def test_each_section_found_logs_its_size_cap_and_whether_it_was_cut(
    monkeypatch: pytest.MonkeyPatch, log_records: list[tuple[str, str]]
) -> None:
    """test-plan §3: Section cap is visible (one log line per section: size, estimated tokens, cap,
    kept size, whether cut; a warning when cut)."""
    sections = mixed_sections()

    ingest(monkeypatch, sections)

    for caps in expected_caps(sections, MIXED_LIMIT):
        lines = [
            (level, message)
            for level, message in log_records
            if ACCESSION in message
            and caps["section_key"] in message
            and all(
                re.search(number(caps[name]), message)
                for name in ("chars", "estimated_tokens", "cap_tokens", "kept_chars")
            )
        ]
        assert len(lines) == 1, caps
        level, message = lines[0]
        assert level == ("WARNING" if caps["capped"] else "INFO"), caps
        assert "AAPL" in message
        assert "%s" not in message and "{" not in message
        assert ("true" in message.lower()) is caps["capped"], caps


@pytest.mark.asyncio
async def test_the_ingest_filing_trace_carries_the_section_caps(
    collector: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """test-plan §3: Section cap is visible (the same fields on the `ingest_filing` trace as
    `section_caps`, one entry per section found, in section order)."""
    sections = mixed_sections()
    del sections["market_risk"]

    async with api.lifespan(api.app), trace_boundary("ingest", metadata={}):
        ingest(monkeypatch, sections)

    (run,) = [run for run in collector.runs.values() if run["name"] == "ingest_filing"]
    assert run["extra"]["metadata"]["section_caps"] == expected_caps(sections, MIXED_LIMIT)


@pytest.mark.asyncio
async def test_neither_the_log_nor_the_trace_holds_filing_text(
    collector: Any,
    monkeypatch: pytest.MonkeyPatch,
    log_records: list[tuple[str, str]],
) -> None:
    """test-plan §3: Section cap is visible (neither the log nor the trace holds filing text)."""
    sections = mixed_sections(prefix=SENTINEL)

    async with api.lifespan(api.app), trace_boundary("ingest", metadata={}):
        store = ingest(monkeypatch, sections)

    assert any("zanzibar" in doc.text for doc in store.documents)
    (run,) = [run for run in collector.runs.values() if run["name"] == "ingest_filing"]
    assert "section_caps" in run["extra"]["metadata"]
    assert "zanzibar" not in json.dumps(run["extra"]["metadata"], default=str).lower()
    assert log_records
    assert all("zanzibar" not in message.lower() for _level, message in log_records)
