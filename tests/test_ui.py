from streamlit.testing.v1 import AppTest

from filing_analyst.agent.loop import AgentResult, Step
from filing_analyst.answer import Answer, Citation
from filing_analyst.config import PROJECT_ROOT
from filing_analyst.ui import EXAMPLES, passages, ratio_lines, run_summary, sql_rows

PAGE = str(PROJECT_ROOT / "src" / "filing_analyst" / "ui.py")
CITATIONS = [
    Citation(kind="sql", ref="sql-7f9b40e5bb", ticker="ADBE", section="",
             quote_or_row='{"value": 23769000000.0}'),
    Citation(kind="ratio", ref="ratio-0", ticker="NVDA", section="",
             quote_or_row="operating_margin = 60.38%: operating_income / revenue"),
    Citation(kind="chunk", ref="NVDA-2026-7-0001", ticker="NVDA", section="7",
             quote_or_row="driven by data center compute"),
]  # fmt: skip


def test_sql_rows_become_table_rows_with_their_query() -> None:
    assert sql_rows(CITATIONS) == [{"query": "sql-7f9b40e5bb", "value": 23769000000.0}]


def test_ratio_formulas_are_shown_as_computed() -> None:
    assert ratio_lines(CITATIONS) == ["operating_margin = 60.38%: operating_income / revenue"]


def test_passages_show_the_quote_and_the_full_text() -> None:
    full = {"NVDA-2026-7-0001": "Revenue growth was driven by data center compute."}
    assert passages(CITATIONS, full) == [{
        "title": "NVDA 10-K, Item 7 (NVDA-2026-7-0001)",
        "quote": "driven by data center compute",
        "text": "Revenue growth was driven by data center compute.",
    }]  # fmt: skip


def test_summary_says_when_an_answer_came_from_the_cache() -> None:
    answer = Answer(answer="x", citations=[], refused=False, steps=2, tokens=0, cost_eur=0.0)
    step = Step(number=1, tool="query_financials", arguments="{}", result="1 rows", error=False)
    result = AgentResult(answer=answer, trace=[step], stop_reason="done", untraced_numbers=[])
    assert run_summary(result, 0.26) == "1 tool step · 2 LLM calls · from cache, 0 tokens · 0.3 s"


def test_page_renders_and_an_example_fills_the_question() -> None:
    """Runs the real page headless; nothing is asked, so no models load and no tokens."""
    app = AppTest.from_file(PAGE).run()
    assert not app.exception
    assert set(EXAMPLES) <= {b.label for b in app.button}
    assert "5 of 5 left" in app.caption[0].value
    next(b for b in app.button if b.label == "A number").click().run()
    assert app.text_area[0].value == EXAMPLES["A number"]
