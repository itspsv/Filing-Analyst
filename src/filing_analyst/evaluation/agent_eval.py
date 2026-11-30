"""Run the agent (LangGraph) on a question set and score each answer with code checks.

passed = refused when it must, otherwise: not refused, every expected figure written (exactly
         for the dev set, within 1% for the golden set; an exact unit change like
         "$132.175 billion" counts), a SQL or ratio citation behind the figures, and a passage
         cited for every company the question needs text from.
Expected figures come from DuckDB and compute_ratio, never an LLM. Two sets:
  dev    evals/agent_questions.jsonl  10 questions the agent was tuned on in Week 3
  golden evals/golden.jsonl           50 held-out questions (Week 4)

    uv run python -m filing_analyst.evaluation.agent_eval [--set golden] [--limit 3] [--ids g01]

A run longer than one day's token budget: each score is saved as soon as it is made, no
question starts unless a full question's budget is left, and --resume continues the next day.
The report then holds every question's real tokens and time, not a cached replay's zeros.
"""

import argparse
import json
import math
import re
import statistics
import time
from collections.abc import Callable, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from filing_analyst.agent.compose import CHUNK_REF, NUMBER, SCALED, UNITS
from filing_analyst.agent.graph import run_graph
from filing_analyst.agent.loop import TOKEN_BUDGET, AgentClient, AgentResult
from filing_analyst.agent.tools import ToolRunner
from filing_analyst.answer import load_default_search
from filing_analyst.config import COMPANY_NAMES, Settings
from filing_analyst.llm import DailyBudgetExceeded, LLMClient, LLMError

TOLERANCE = Decimal("0.01")  # "within 1%", reported next to exact matches
# name -> (question file, pass tolerance, report prefix)
SETS = {
    "dev": ("agent_questions.jsonl", Decimal(0), "agent_report"),
    "golden": ("golden.jsonl", TOLERANCE, "golden_report"),  # 1%, as CLAUDE.md section 9
}
# A percentage and its sign: a minus ("-" or the Unicode minus) right before the number, or a
# word of decrease right before it ("fell by 46.50%"). Baseline Nov 30: the sign was ignored, so
# 3 correct negative-growth answers failed (and "-2.93%" would have passed for +2.93%).
PERCENT = re.compile(r"(?:(?<!\w)([-\u2212]))?(\d[\d,]*(?:\.\d+)?)\s*%")
DECREASE_BEFORE = re.compile(
    r"\b(?:decreas|declin|fell|fall|dropp?|shr[ai]nk|down|lower|contract)\w*\s+(?:by\s+)?"
    r"(?:about\s+|approximately\s+|roughly\s+|nearly\s+|around\s+)?$",
    re.I,
)


class Figure(BaseModel):
    what: str
    value: float | None = None  # a SQL value in US dollars
    percent: str | None = None  # a compute_ratio result, e.g. "46.78%"
    # where the expected figure comes from, so a test can recompute it from DuckDB:
    # {"ticker", "label", "fiscal_year"} or {"ratio": name, "inputs": {name: {...}}}
    source: dict | None = None


class AgentItem(BaseModel):
    qid: str
    kind: Literal["text", "number", "mixed", "refuse"]
    question: str
    figures: list[Figure]
    cite_tickers: list[str]
    must_refuse: bool
    why: str
    reference_chunks: list[str] = []  # passages that answer a text part (reported, not passed)
    expected_winner: str | None = None  # ticker with the larger figure in a "which had higher"


class AgentScore(BaseModel):
    qid: str
    kind: str
    question: str
    answer: str
    passed: bool
    problems: list[str]
    refused: bool
    refusal_reason: str | None
    stop_reason: str
    figures_exact: int
    figures_within_1pct: int
    figures_expected: int
    citations: dict[str, int]  # by kind: chunk, sql, ratio
    reference_cited: bool | None = None  # None when the question lists no reference passages
    winner_first: bool | None = None  # winner named in the first sentence; None if no winner
    dropped_citations: int
    untraced_numbers: list[str]
    tools: list[str]
    llm_calls: int
    tokens: int
    seconds: float
    error: str | None = None


def load_agent_items(path: Path) -> list[AgentItem]:
    return [AgentItem.model_validate_json(line) for line in path.read_text().splitlines() if line]


def _decimal(text: str) -> Decimal:
    return Decimal(text.replace(",", "").rstrip("."))


def signed_percents(text: str) -> list[Decimal]:
    """Each percentage with its sign. An explicit minus wins, so "decreased by -2.93%" reads
    as -2.93: the number is right; the double negative is left to the judge."""
    percents = []
    for m in PERCENT.finditer(text):
        value = _decimal(m.group(2))
        if m.group(1) or DECREASE_BEFORE.search(text[max(0, m.start() - 40) : m.start()]):
            value = -value
        percents.append(value)
    return percents


def written_numbers(answer: str) -> tuple[list[Decimal], list[Decimal]]:
    """(amounts in plain units, signed percentages) written in an answer."""
    text = CHUNK_REF.sub(" ", answer)
    percents = signed_percents(text)
    text = PERCENT.sub(" ", text)
    amounts = [_decimal(n) * UNITS[unit.lower()] for n, unit in SCALED.findall(text)]
    amounts += [_decimal(n) for n in NUMBER.findall(SCALED.sub(" ", text))]
    return amounts, percents


def figure_found(figure: Figure, answer: str, tolerance: Decimal = Decimal(0)) -> bool:
    amounts, percents = written_numbers(answer)
    if figure.percent is not None:
        target, written = _decimal(figure.percent.rstrip("%")), percents
    else:
        target, written = Decimal(str(figure.value)), amounts
    return any(abs(w - target) <= tolerance * abs(target) for w in written)


FIRST_SENTENCE = re.compile(r"(?<=[.!?])\s")


def names_winner_first(answer: str, ticker: str) -> bool:
    """Does the first sentence name the winner, by ticker or company name?"""
    first = FIRST_SENTENCE.split(answer.strip(), maxsplit=1)[0].lower()
    names = [ticker, *COMPANY_NAMES[ticker].replace(")", "").split(" (")]
    return any(name.lower() in first for name in names)


def score(
    item: AgentItem, result: AgentResult, seconds: float, tolerance: Decimal = Decimal(0)
) -> AgentScore:
    """tolerance decides the pass rule (0 = exact); exact and within-1% are always reported."""
    a = result.answer
    kinds = {k: sum(c.kind == k for c in a.citations) for k in ("chunk", "sql", "ratio")}
    exact = [figure_found(f, a.answer) for f in item.figures]
    near = [figure_found(f, a.answer, TOLERANCE) for f in item.figures]
    passing = [figure_found(f, a.answer, tolerance) for f in item.figures]
    cited_chunks = {c.ref for c in a.citations if c.kind == "chunk"}
    reference = bool(cited_chunks & set(item.reference_chunks)) if item.reference_chunks else None
    winner = names_winner_first(a.answer, item.expected_winner) if item.expected_winner else None
    problems = []
    if item.must_refuse != a.refused:
        problems.append("should refuse" if item.must_refuse else f"refused ({a.refusal_reason})")
    if not item.must_refuse and not a.refused:
        missing = [f.what for f, ok in zip(item.figures, passing, strict=True) if not ok]
        problems += [f"figure missing: {what}" for what in missing]
        if item.figures and not (kinds["sql"] or kinds["ratio"]):
            problems.append("figures without a SQL or ratio citation")
        cited = {c.ticker for c in a.citations if c.kind == "chunk"}
        problems += [f"no passage cited for {t}" for t in item.cite_tickers if t not in cited]
    return AgentScore(
        qid=item.qid, kind=item.kind, question=item.question, answer=a.answer,
        passed=not problems, problems=problems, refused=a.refused,
        refusal_reason=a.refusal_reason, stop_reason=result.stop_reason,
        figures_exact=sum(exact), figures_within_1pct=sum(near),
        figures_expected=len(item.figures), citations=kinds, reference_cited=reference,
        winner_first=winner,
        dropped_citations=a.dropped_citations, untraced_numbers=result.untraced_numbers,
        tools=[s.tool for s in result.trace], llm_calls=a.steps, tokens=a.tokens,
        seconds=round(seconds, 2),
    )  # fmt: skip


def failed(item: AgentItem, error: Exception, seconds: float) -> AgentScore:
    return AgentScore(
        qid=item.qid, kind=item.kind, question=item.question, answer="", passed=False,
        problems=["run failed"], refused=False, refusal_reason=None, stop_reason="error",
        figures_exact=0, figures_within_1pct=0, figures_expected=len(item.figures),
        citations={}, dropped_citations=0, untraced_numbers=[], tools=[], llm_calls=0,
        tokens=0, seconds=round(seconds, 2), error=str(error)[:300],
    )  # fmt: skip


Run = Callable[[str, AgentClient, ToolRunner], AgentResult]


def run_items(
    items: Sequence[AgentItem],
    client: AgentClient,
    runner: ToolRunner,
    run: Run = run_graph,
    tolerance: Decimal = Decimal(0),
    save: Callable[[AgentScore], None] = lambda score: None,
    budget_left: Callable[[], int] | None = None,
    skip_uncached: bool = False,
) -> list[AgentScore]:
    """Stops before a question when less than one question's token budget is left today, so
    no question is split across two days (its second half would replay from the cache).
    skip_uncached (with a daily limit of 0): a question that needs a new LLM call is left
    unscored for a later --resume run instead of stopping the run."""
    scores = []
    for item in items:
        if budget_left is not None and (left := budget_left()) < TOKEN_BUDGET:
            print(f"stop before {item.qid}: {left:,} tokens left today, a question may use "
                  f"{TOKEN_BUDGET:,}")  # fmt: skip
            break
        started = time.perf_counter()
        try:
            result = run(item.question, client, runner)
        except DailyBudgetExceeded:
            if not skip_uncached:
                raise  # out of budget: stop; a rerun resumes from the cache
            print(f"{item.qid} not fully in the cache: left for a run with tokens")
            continue
        except LLMError as err:
            scores.append(failed(item, err, time.perf_counter() - started))
        else:
            scores.append(score(item, result, time.perf_counter() - started, tolerance))
        s = scores[-1]
        save(s)
        print(f"{s.qid} {s.kind:<6} {'PASS' if s.passed else 'FAIL'} {s.tokens:>6} tokens "
              f"{s.seconds:5.1f} s  tools {s.tools}  {'; '.join(s.problems)}")  # fmt: skip
    return scores


def summarize(scores: Sequence[AgentScore]) -> dict:
    n = len(scores)
    seconds = sorted(s.seconds for s in scores)
    by_kind = {}
    for kind in ("text", "number", "mixed", "refuse"):
        group = [s for s in scores if s.kind == kind]
        if group:
            by_kind[kind] = f"{sum(s.passed for s in group)}/{len(group)}"
    expected = sum(s.figures_expected for s in scores)
    with_reference = [s for s in scores if s.reference_cited is not None]
    with_winner = [s for s in scores if s.winner_first is not None]
    return {
        "questions": n,
        "passed": sum(s.passed for s in scores),
        "passed_by_kind": by_kind,
        "failed_runs": sum(s.error is not None for s in scores),
        "figures_exact": f"{sum(s.figures_exact for s in scores)}/{expected}",
        "figures_within_1pct": f"{sum(s.figures_within_1pct for s in scores)}/{expected}",
        "reference_cited": f"{sum(bool(s.reference_cited) for s in with_reference)}"
        f"/{len(with_reference)}",
        "winner_first": f"{sum(bool(s.winner_first) for s in with_winner)}/{len(with_winner)}",
        "untraced_numbers": sum(len(s.untraced_numbers) for s in scores),
        "dropped_citations": sum(s.dropped_citations for s in scores),
        "tokens_total": sum(s.tokens for s in scores),
        "tokens_mean": round(statistics.mean(s.tokens for s in scores)),
        "llm_calls_mean": round(statistics.mean(s.llm_calls for s in scores), 1),
        "seconds_p50": round(statistics.median(seconds), 2),
        "seconds_p95": seconds[math.ceil(0.95 * n) - 1],
    }


def load_scores(path: Path) -> list[AgentScore]:
    if not path.exists():
        return []
    return [AgentScore.model_validate_json(line) for line in path.read_text().splitlines() if line]


def append_score(path: Path, s: AgentScore) -> None:
    with path.open("a") as f:
        f.write(s.model_dump_json() + "\n")


def in_item_order(items: Sequence[AgentItem], scores: Sequence[AgentScore]) -> list[AgentScore]:
    """Scores for all items in question order, or [] while some are still missing."""
    by_qid = {s.qid: s for s in scores}
    return [by_qid[i.qid] for i in items] if all(i.qid in by_qid for i in items) else []


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the agent on a question set.")
    parser.add_argument("--set", choices=sorted(SETS), default="dev", help="question set")
    parser.add_argument("--model", default=None, help="override LLM_MODEL")
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--ids", default=None, help="comma-separated qids, e.g. a01,a07")
    parser.add_argument("--resume", action="store_true", help="continue a stopped run")
    parser.add_argument("--cache-only", action="store_true",
                        help="replay from the LLM cache at 0 tokens; questions that need new "
                        "LLM calls are left for a later --resume run")  # fmt: skip
    args = parser.parse_args()
    settings = Settings()
    if args.model:
        settings = settings.model_copy(update={"llm_model": args.model})
    file, tolerance, prefix = SETS[args.set]
    items = load_agent_items(settings.evals_dir / file)
    if args.ids:
        items = [i for i in items if i.qid in args.ids.split(",")]
    items = items[: args.limit]
    model = settings.llm_model.split("/")[-1]
    partial = settings.evals_dir / f"{prefix}_partial_{model}.jsonl"
    if partial.exists() and not args.resume:
        parser.error(f"{partial} exists: add --resume to continue it, or delete it")
    done = load_scores(partial)
    todo = [i for i in items if i.qid not in {s.qid for s in done}]
    print(f"{len(done)} questions already scored, {len(todo)} to run")
    search = load_default_search(settings)
    search("warm-up", None)  # model loading stays out of the timings
    runner = ToolRunner(search, settings.facts_db)
    if args.cache_only:  # a cache miss raises before any API call
        settings = settings.model_copy(update={"llm_daily_token_limit": 0})
    client = LLMClient(settings)
    new = run_items(todo, client, runner, tolerance=tolerance,
                    save=lambda s: append_score(partial, s),
                    budget_left=None if args.cache_only else client.tokens_left_today,
                    skip_uncached=args.cache_only)  # fmt: skip
    scores = in_item_order(items, done + new)
    if not scores:
        print(f"\n{len(done) + len(new)}/{len(items)} scored, saved in {partial}. Run again "
              "with --resume once the 24 h window has freed the budget.")  # fmt: skip
        return
    summary = summarize(scores)
    print(f"\n{settings.llm_model}: {json.dumps(summary, indent=2)}")
    out = settings.evals_dir / f"{prefix}_{model}.json"
    report = {"model": settings.llm_model, "set": args.set, "summary": summary,
              "questions": [s.model_dump() for s in scores]}  # fmt: skip
    out.write_text(json.dumps(report, indent=2))
    partial.unlink(missing_ok=True)  # every score is in the report now
    print(f"report: {out}")


if __name__ == "__main__":
    main()
