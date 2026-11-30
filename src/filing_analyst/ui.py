"""Streamlit demo page: ask the agent, see the answer and how it was found.

    uv run streamlit run src/filing_analyst/ui.py

The agent runs in this process (one port, no separate API server). The example questions
are golden-set questions already in the LLM cache, so they answer at once and cost nothing.
"""

import json
import time
from collections.abc import Sequence

import streamlit as st

from filing_analyst.agent.graph import run_graph
from filing_analyst.agent.loop import AgentResult
from filing_analyst.agent.tools import ToolRunner
from filing_analyst.answer import Citation, load_default_search
from filing_analyst.config import COMPANY_LIST, Settings
from filing_analyst.llm import DailyBudgetExceeded, LLMClient, LLMError
from filing_analyst.parse.chunk import load_chunks

EXAMPLES = {  # golden g01, g34, g27, g33
    "A number": "What was Adobe's total revenue in fiscal year 2025, in US dollars?",
    "A ratio and its reasons": "What was NVIDIA's operating margin in fiscal year 2026 as a "
    "percentage, and what does its 10-K say drove its revenue?",
    "A risk from the text": "What does Qualcomm's latest 10-K say about customer "
    "concentration, for example its dependence on Apple?",
    "A comparison": "Which had higher revenue in fiscal year 2025, Qualcomm or Broadcom? "
    "Give both revenues in US dollars.",
}
MAX_NEW_QUESTIONS = 5  # per visitor session: one visitor cannot use up the day's free budget


def sql_rows(citations: Sequence[Citation]) -> list[dict]:
    """The cited SQL rows as table rows, with the query id they came from."""
    return [{"query": c.ref, **json.loads(c.quote_or_row)} for c in citations if c.kind == "sql"]


def ratio_lines(citations: Sequence[Citation]) -> list[str]:
    return [c.quote_or_row for c in citations if c.kind == "ratio"]


def passages(citations: Sequence[Citation], chunk_text: dict[str, str]) -> list[dict]:
    """Each cited passage: a title, the quote the answer relies on, and the full text."""
    return [
        {"title": f"{c.ticker} 10-K, Item {c.section} ({c.ref})", "quote": c.quote_or_row,
         "text": chunk_text.get(c.ref, "")}
        for c in citations if c.kind == "chunk"
    ]  # fmt: skip


def plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


def run_summary(result: AgentResult, seconds: float) -> str:
    a = result.answer
    cost = "from cache, 0 tokens" if a.tokens == 0 else f"{a.tokens:,} tokens"
    steps, calls = plural(len(result.trace), "tool step"), plural(a.steps, "LLM call")
    return f"{steps} · {calls} · {cost} · {seconds:.1f} s"


@st.cache_resource(show_spinner="Loading the search models (about 20 s, once)...")
def load() -> tuple[LLMClient, ToolRunner, dict[str, str]]:
    settings = Settings()
    runner = ToolRunner(load_default_search(settings), settings.facts_db)
    chunk_text = {c.chunk_id: c.text for c in load_chunks(settings.chunks_dir / "fixed.jsonl")}
    return LLMClient(settings), runner, chunk_text


def show_result(result: AgentResult, seconds: float, chunk_text: dict[str, str]) -> None:
    a = result.answer
    if a.refused:
        st.warning(f"{a.answer} ({a.refusal_reason})")
    else:
        st.markdown(a.answer)
    if result.untraced_numbers:
        st.warning("Numbers not found in the evidence: " + ", ".join(result.untraced_numbers))
    st.caption(run_summary(result, seconds))

    st.subheader("How it was found")
    for step in result.trace:
        icon = "❌" if step.error else "✅"
        st.markdown(f"{icon} **{step.tool}**: {step.result}")
    if rows := sql_rows(a.citations):
        st.markdown("**Database rows (SEC XBRL)**")
        st.dataframe(rows, hide_index=True)
    for line in ratio_lines(a.citations):
        st.markdown(f"**Computed in code:** `{line}`")
    for p in passages(a.citations, chunk_text):
        with st.expander(p["title"]):
            st.markdown(f"> {p['quote']}")
            st.caption(p["text"])


def main() -> None:
    st.set_page_config(page_title="Filing Analyst", page_icon="📄")
    st.title("Filing Analyst")
    st.write("Answers about 20 large US companies from their latest 10-K filings. Every number "
             "comes from a database row or a ratio computed in code; every claim cites a "
             "passage.")  # fmt: skip
    with st.expander("Companies covered"):
        st.write(COMPANY_LIST)

    st.markdown("**Try an example** (answers at once from the cache):")
    columns = st.columns(2)
    for i, (label, text) in enumerate(EXAMPLES.items()):
        if columns[i % 2].button(label, width="stretch"):
            st.session_state["question"] = text
    question = st.text_area("Or ask your own question", key="question", max_chars=500)
    asked = st.session_state.setdefault("new_questions", 0)
    left = MAX_NEW_QUESTIONS - asked
    st.caption(f"New questions take 30 s to 3 min on the free LLM tier. "
               f"{left} of {MAX_NEW_QUESTIONS} left in this session.")  # fmt: skip
    if not st.button("Ask", type="primary") or len(question.strip()) < 3:
        return
    if question not in EXAMPLES.values() and asked >= MAX_NEW_QUESTIONS:
        st.warning("You have used the new questions for this session. The examples still work.")
        return

    client, runner, chunk_text = load()
    started = time.perf_counter()
    try:
        with st.spinner("Searching filings, querying the database, checking citations..."):
            result = run_graph(question, client, runner)
    except DailyBudgetExceeded:
        st.warning("Today's free LLM budget is used up. The examples still work; try again "
                   "tomorrow.")  # fmt: skip
        return
    except LLMError as err:
        st.error(f"The LLM call failed: {err}")
        return
    if result.answer.tokens:
        st.session_state["new_questions"] = asked + 1
    show_result(result, time.perf_counter() - started, chunk_text)


if __name__ == "__main__":
    main()
