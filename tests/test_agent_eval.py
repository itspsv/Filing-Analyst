import re
from decimal import Decimal
from pathlib import Path

import pytest
from agent_helpers import ScriptedClient, call, make_facts_db, says

from filing_analyst.agent.compose import DraftAgentAnswer, SqlCitation
from filing_analyst.agent.loop import AgentResult
from filing_analyst.agent.tools import ToolRunner
from filing_analyst.answer import Answer, Citation
from filing_analyst.config import PROJECT_ROOT
from filing_analyst.evaluation.agent_eval import (
    TOLERANCE,
    AgentItem,
    AgentScore,
    Figure,
    append_score,
    figure_found,
    in_item_order,
    load_agent_items,
    load_scores,
    run_items,
    score,
    summarize,
    written_numbers,
)
from filing_analyst.llm import DailyBudgetExceeded

MARGIN = Figure(what="NVDA gross margin FY2026", percent="71.07%")
REVENUE = Figure(what="NVDA revenue FY2026", value=215938000000)


def item(kind: str = "mixed", figures=(MARGIN,), tickers=("NVDA",), refuse=False) -> AgentItem:
    return AgentItem(qid="t1", kind=kind, question="Q?", figures=list(figures),
                     cite_tickers=list(tickers), must_refuse=refuse, why="test")  # fmt: skip


def cite(kind: str, ticker: str = "NVDA") -> Citation:
    return Citation(kind=kind, ref="x", ticker=ticker, section="", quote_or_row="")


def result(text: str, citations: list[Citation], refused: bool = False) -> AgentResult:
    a = Answer(answer=text, citations=citations, refused=refused, steps=3, tokens=900,
               cost_eur=0.0, refusal_reason="model refused" if refused else None)  # fmt: skip
    return AgentResult(answer=a, trace=[], stop_reason="model finished", untraced_numbers=[])


def test_written_numbers_reads_units_and_percents_and_skips_chunk_ids() -> None:
    amounts, percents = written_numbers("Revenue was $215.938 billion [NVDA-2026-7-0001]; 71.07%.")
    assert amounts == [Decimal("215938000000.000")]
    assert percents == [Decimal("71.07")]


@pytest.mark.parametrize(
    ("text", "exact", "near"),
    [
        ("revenue of $215,938,000,000", True, True),
        ("revenue of $215,938 million", True, True),
        ("revenue of $215.9 billion", False, True),  # rounded: not exact, within 1%
        ("revenue of $200 billion", False, False),
    ],
)
def test_amounts_match_exactly_or_within_one_percent(text: str, exact: bool, near: bool) -> None:
    assert figure_found(REVENUE, text) is exact
    assert figure_found(REVENUE, text, TOLERANCE) is near


def test_percent_must_match_the_ratio_result() -> None:
    assert figure_found(MARGIN, "a gross margin of 71.07%")
    assert not figure_found(MARGIN, "a gross margin of 71.1%")
    assert figure_found(MARGIN, "a gross margin of 71.1%", TOLERANCE)
    assert not figure_found(MARGIN, "71.07 billion")  # a number without % is not a percent


def test_full_answer_passes() -> None:
    r = result("Gross margin was 71.07% [NVDA-2026-1A-0063].", [cite("ratio"), cite("chunk")])
    s = score(item(), r, 1.0)
    assert s.passed and s.problems == [] and s.figures_exact == 1
    assert s.citations == {"chunk": 1, "sql": 0, "ratio": 1}


@pytest.mark.parametrize(
    ("text", "citations", "problem"),
    [
        ("Gross margin was 71.1%.", [cite("ratio"), cite("chunk")], "figure missing"),
        ("Gross margin was 71.07%.", [cite("chunk")], "without a SQL or ratio citation"),
        ("Gross margin was 71.07%.", [cite("ratio"), cite("chunk", "AMD")], "no passage cited"),
    ],
)
def test_each_missing_part_is_named(text: str, citations: list[Citation], problem: str) -> None:
    s = score(item(), result(text, citations), 1.0)
    assert not s.passed
    assert any(problem in p for p in s.problems), s.problems


def test_refusals_are_scored_both_ways() -> None:
    must = item(kind="refuse", figures=(), tickers=(), refuse=True)
    assert score(must, result("x", [], refused=True), 1.0).passed
    assert score(must, result("It was 40%.", [cite("ratio")]), 1.0).problems == ["should refuse"]
    wrongly = score(item(), result("x", [], refused=True), 1.0)
    assert wrongly.problems == ["refused (model refused)"]


def test_end_to_end_with_a_scripted_model(tmp_path: Path) -> None:
    """The real graph, tools and checks; only the model is scripted."""
    db = make_facts_db(tmp_path / "facts.duckdb")
    sql = "SELECT label, value FROM facts WHERE ticker = 'NVDA' ORDER BY label"
    steps = [
        says(call("query_financials", {"sql": sql})),
        says(
            call(
                "compute_ratio",
                {
                    "name": "gross_margin",
                    "inputs": {"gross_profit": 153463000000, "revenue": 215938000000},
                },
            )
        ),  # fmt: skip
        says(),
    ]

    def compose(prompt: str) -> DraftAgentAnswer:
        qid = re.search(r'<sql id="(sql-[0-9a-f]+)">', prompt).group(1)
        rows = [SqlCitation(query_id=qid, row=0)]
        return DraftAgentAnswer(
            answer="NVIDIA's FY2026 gross margin was 71.07%.",
            refused=False,
            chunk_citations=[],
            sql_citations=rows,
            ratio_citations=[0],
        )

    number = item(kind="number", tickers=())
    scores = run_items([number], ScriptedClient(steps, compose), ToolRunner(lambda q, t: [], db))
    assert scores[0].passed, scores[0].problems
    assert scores[0].tools == ["query_financials", "compute_ratio"]
    summary = summarize(scores)
    assert summary["passed"] == 1 and summary["figures_exact"] == "1/1"


def test_question_file_is_valid_and_balanced() -> None:
    items = load_agent_items(PROJECT_ROOT / "evals" / "agent_questions.jsonl")
    assert len(items) == 10 and len({i.qid for i in items}) == 10
    assert sum(i.must_refuse for i in items) == 1
    for i in items:
        assert i.must_refuse == (i.kind == "refuse")
        assert all((f.value is None) != (f.percent is None) for f in i.figures)
        assert bool(i.figures) == (i.kind in ("number", "mixed"))
        assert bool(i.cite_tickers) == (i.kind in ("text", "mixed"))


def test_golden_pass_rule_allows_one_percent_and_reports_exact() -> None:
    rounded = result("NVIDIA's revenue was $215.9 billion.", [cite("sql")])
    number = item(kind="number", figures=(REVENUE,), tickers=())
    assert not score(number, rounded, 1.0).passed  # dev rule: exact
    golden = score(number, rounded, 1.0, TOLERANCE)
    assert golden.passed and golden.figures_exact == 0 and golden.figures_within_1pct == 1


def test_reference_passages_are_reported_not_required() -> None:
    labelled = item(kind="text", figures=(), tickers=("NVDA",))
    labelled.reference_chunks = ["NVDA-2026-1A-0063"]
    other = Citation(kind="chunk", ref="NVDA-2026-1A-0064", ticker="NVDA", section="1A",
                     quote_or_row="")  # fmt: skip
    s = score(labelled, result("Export controls ...", [other]), 1.0)
    assert s.passed and s.reference_cited is False
    unlabelled = score(item(), result("71.07%", [cite("ratio"), cite("chunk")]), 1.0)
    assert unlabelled.reference_cited is None


def test_winner_in_the_first_sentence_is_reported_not_required() -> None:
    """g33 (Pranav's review): a comparison answer should lead with the higher company."""
    compare = item(kind="number", figures=(), tickers=())
    compare.expected_winner = "AVGO"
    leads = "Broadcom had higher revenue than Qualcomm in fiscal year 2025. Qualcomm: ..."
    buried = "Qualcomm reported $44.284 billion. Broadcom reported $63.887 billion."
    sql = [cite("sql")]
    assert score(compare, result(leads, sql), 1.0).winner_first is True
    late = score(compare, result(buried, sql), 1.0)
    assert late.winner_first is False and late.passed
    assert score(item(), result("71.07%", [cite("ratio"), cite("chunk")]), 1.0).winner_first is None


def numbered(n: int) -> list[AgentItem]:
    items = [item() for _ in range(n)]
    for k, i in enumerate(items, 1):
        i.qid = f"g{k:02d}"
    return items


def fake_run(question: str, client, runner) -> AgentResult:
    return result("71.07%", [cite("ratio"), cite("chunk")])


def test_budget_guard_stops_before_a_question_not_inside_it() -> None:
    """A question split over two days would replay its first half from the cache at 0 tokens."""
    left = iter([30_000, 23_999])
    saved: list[AgentScore] = []
    scores = run_items(numbered(3), None, None, run=fake_run, save=saved.append,
                       budget_left=lambda: next(left))  # fmt: skip
    assert [s.qid for s in scores] == ["g01"] and saved == scores


def test_resume_merges_both_days_in_question_order(tmp_path: Path) -> None:
    items, partial = numbered(3), tmp_path / "partial.jsonl"
    for s in run_items(items[1:2], None, None, run=fake_run):  # day 1 reached only g02
        append_score(partial, s)
    done = load_scores(partial)
    assert in_item_order(items, done) == []  # incomplete: no report yet
    todo = [i for i in items if i.qid not in {s.qid for s in done}]
    assert [i.qid for i in todo] == ["g01", "g03"]
    day2 = run_items(todo, None, None, run=fake_run)
    merged = in_item_order(items, done + day2)
    assert [s.qid for s in merged] == ["g01", "g02", "g03"]
    assert merged[1].tokens == 900  # day 1's real tokens kept, not a cached replay's 0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Tesla's net income fell by 46.50% from 2024 to 2025.", True),
        ("Qualcomm's revenue decreased by 2.63%.", True),
        ("Revenue declined approximately 2.63% year over year.", True),
        ("Growth was -2.63%.", True),
        ("Growth was \u22122.63%.", True),  # Unicode minus
        ("Revenue decreased by -2.63%.", True),  # double negative: number right, wording to judge
        ("Qualcomm's revenue grew by 2.63%.", False),  # wrong direction now fails
        ("Revenue changed 2.63%.", False),  # no sign at all is read as positive
    ],
)
def test_negative_growth_needs_a_minus_or_a_word_of_decrease(text: str, expected: bool) -> None:
    """Baseline Nov 30: g16, g17, g35 were right but failed; the sign was ignored both ways."""
    drop = Figure(what="QCOM revenue growth", percent="-2.63%")
    target = drop if "46.50" not in text else Figure(what="TSLA growth", percent="-46.50%")
    assert figure_found(target, text) is expected


def test_positive_percent_is_not_turned_negative_by_unrelated_words() -> None:
    assert figure_found(MARGIN, "Gross margin was 71.07%, down from 75.0% a year ago.")


def test_cache_only_skips_questions_that_need_new_llm_calls() -> None:
    def run(question: str, client, runner) -> AgentResult:
        if question == "needs tokens":
            raise DailyBudgetExceeded("limit 0")
        return fake_run(question, client, runner)

    items = numbered(3)
    items[1].question = "needs tokens"
    scores = run_items(items, None, None, run=run, skip_uncached=True)
    assert [s.qid for s in scores] == ["g01", "g03"]  # g02 waits for a --resume run
    with pytest.raises(DailyBudgetExceeded):
        run_items(items, None, None, run=run)  # a normal run still stops
