"""The golden set is the Week 4 test: its expected answers must be right before any run."""

from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from filing_analyst.config import COMPANIES, PROJECT_ROOT, Settings
from filing_analyst.evaluation.agent_eval import load_agent_items
from filing_analyst.evaluation.golden import SourceError, connect, expected, fact_value
from filing_analyst.parse.chunk import load_chunks

EVALS = PROJECT_ROOT / "evals"
GOLDEN = load_agent_items(EVALS / "golden.jsonl")


def test_fifty_questions_with_the_planned_mix() -> None:
    assert len(GOLDEN) == 50 and len({i.qid for i in GOLDEN}) == 50
    assert Counter(i.kind for i in GOLDEN) == {"number": 18, "mixed": 14, "text": 13, "refuse": 5}


def test_each_kind_has_the_right_parts() -> None:
    for i in GOLDEN:
        assert i.must_refuse == (i.kind == "refuse"), i.qid
        assert bool(i.figures) == (i.kind in ("number", "mixed")), i.qid
        assert all(f.source and (f.value is None) != (f.percent is None) for f in i.figures)
        assert bool(i.cite_tickers) == bool(i.reference_chunks), i.qid
        assert set(i.cite_tickers) <= set(COMPANIES), i.qid
        if i.kind == "text":
            assert i.cite_tickers, i.qid


def test_held_out_from_the_week_3_dev_questions() -> None:
    """The agent was tuned on the dev set; reusing those questions would flatter the score."""
    dev = {i.question.lower() for i in load_agent_items(EVALS / "agent_questions.jsonl")}
    assert not dev & {i.question.lower() for i in GOLDEN}


@pytest.fixture(scope="module")
def settings() -> Settings:
    try:
        s = Settings()
    except ValidationError:
        pytest.skip("SEC_USER_AGENT not set in .env")
    if not s.facts_db.exists():
        pytest.skip("facts.duckdb missing; run the pipeline first")
    return s


@pytest.mark.data
def test_every_expected_figure_matches_duckdb(settings: Settings) -> None:
    con = connect(settings.facts_db)
    for i in GOLDEN:
        for f in i.figures:
            assert expected(con, f.source) == (f.percent or f.value), (i.qid, f.what)


@pytest.mark.data
def test_expected_winner_has_the_larger_figure(settings: Settings) -> None:
    con = connect(settings.facts_db)
    for i in (i for i in GOLDEN if i.expected_winner):
        values = {f.source["ticker"]: expected(con, f.source) for f in i.figures}
        assert max(values, key=values.get) == i.expected_winner, i.qid


@pytest.mark.data
def test_a_source_must_point_to_exactly_one_fact(settings: Settings) -> None:
    con = connect(settings.facts_db)
    with pytest.raises(SourceError, match="matches 0 facts"):
        fact_value(con, {"ticker": "AMZN", "label": "total_liabilities", "fiscal_year": 2025})


@pytest.mark.data
def test_reference_passages_exist_and_belong_to_the_cited_company(settings: Settings) -> None:
    path = Path(settings.data_dir) / "chunks" / "fixed.jsonl"
    if not path.exists():
        pytest.skip("chunks missing; run the chunker first")
    ticker_of = {c.chunk_id: c.ticker for c in load_chunks(path)}
    for i in GOLDEN:
        for chunk_id in i.reference_chunks:
            assert ticker_of.get(chunk_id) in i.cite_tickers, (i.qid, chunk_id)
