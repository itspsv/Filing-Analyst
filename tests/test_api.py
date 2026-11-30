import re
from pathlib import Path

from agent_helpers import ScriptedClient, call, make_facts_db, says
from fastapi.testclient import TestClient
from pydantic import BaseModel

from filing_analyst.agent.compose import DraftAgentAnswer, SqlCitation
from filing_analyst.agent.tools import ToolRunner
from filing_analyst.answer import DraftAnswer, DraftCitation
from filing_analyst.api import create_app
from filing_analyst.llm import CallStats, DailyBudgetExceeded, LLMError, Messages
from filing_analyst.parse.chunk import Chunk

WAFERS = Chunk(
    chunk_id="AVGO-2025-1A-0018",
    ticker="AVGO",
    fiscal_year=2025,
    section="1A",
    text="During fiscal year 2025, approximately 95% of the wafers were produced by TSMC.",
    token_count=14,
)
GOOD = DraftAnswer(
    answer="About 95% [AVGO-2025-1A-0018].",
    citations=[DraftCitation(chunk_id=WAFERS.chunk_id, quote="approximately 95% of the wafers")],
    refused=False,
)


class FakeClient:
    def __init__(self, error: Exception | None = None) -> None:
        self.error = error

    def complete_json_with_stats[T: BaseModel](
        self, messages: Messages, task: str, response_model: type[T], max_tokens: int = 0
    ) -> tuple[T, CallStats]:
        if self.error:
            raise self.error
        return response_model.model_validate(GOOD.model_dump()), CallStats(tokens_in=900)

    def cost_eur(self, stats: CallStats) -> float:
        return 0.0


def client(error: Exception | None = None) -> TestClient:
    """For /ask/text: the agent's tool runner is there but never used."""
    unused = ToolRunner(lambda q, t: [], Path("unused.duckdb"), company_names={})
    return TestClient(create_app(lambda q, t: [WAFERS], FakeClient(error), unused))


def test_health() -> None:
    with client() as c:
        assert c.get("/health").json() == {"status": "ok"}


def test_ask_text_returns_a_cited_answer() -> None:
    with client() as c:
        response = c.post("/ask/text", json={"question": "Who makes the wafers?", "ticker": "AVGO"})
    assert response.status_code == 200
    body = response.json()
    assert body["refused"] is False and body["tokens"] == 900
    assert body["citations"][0]["ref"] == "AVGO-2025-1A-0018"


def test_unknown_company_is_a_normal_refusal_not_an_error() -> None:
    with client() as c:
        body = c.post("/ask/text", json={"question": "Intel risks?", "ticker": "INTC"}).json()
    assert body["refused"] is True and body["refusal_reason"] == "company not covered"


def test_bad_requests_are_rejected_with_422() -> None:
    with client() as c:
        assert c.post("/ask/text", json={"question": "hi"}).status_code == 422  # too short
        assert c.post("/ask/text", json={"question": "Valid?", "admin": True}).status_code == 422
        assert c.post("/ask/text", json={}).status_code == 422


def test_llm_problems_map_to_clear_http_errors() -> None:
    with client(DailyBudgetExceeded("190000 used")) as c:
        response = c.post("/ask/text", json={"question": "Who makes the wafers?", "ticker": "AVGO"})
        assert response.status_code == 503 and "budget" in response.json()["detail"]
    with client(LLMError("HTTP 500")) as c:
        response = c.post("/ask/text", json={"question": "Who makes the wafers?", "ticker": "AVGO"})
        assert response.status_code == 502


SQL = "SELECT value FROM facts WHERE ticker = 'NVDA' AND label = 'revenue' AND fiscal_year = 2026"


def compose_from_sql(prompt: str) -> DraftAgentAnswer:
    query_id = re.search(r'<sql id="(sql-[0-9a-f]+)">', prompt).group(1)
    return DraftAgentAnswer(answer="NVIDIA's FY2026 revenue was $215,938,000,000.",
                            refused=False, chunk_citations=[], ratio_citations=[],
                            sql_citations=[SqlCitation(query_id=query_id, row=0)])  # fmt: skip


def agent_client(tmp_path: Path, model: ScriptedClient) -> TestClient:
    db = make_facts_db(tmp_path / "facts.duckdb")
    runner = ToolRunner(lambda q, t: [], db, company_names={"NVDA": "NVIDIA CORP"})
    return TestClient(create_app(lambda q, t: [], model, runner))


def test_ask_runs_the_agent_and_returns_sql_citations_and_trace(tmp_path: Path) -> None:
    """The real graph, SQL guard and citation checks; only the model is scripted."""
    model = ScriptedClient([says(call("query_financials", {"sql": SQL})), says()],
                           compose_from_sql)  # fmt: skip
    with agent_client(tmp_path, model) as c:
        response = c.post("/ask", json={"question": "NVIDIA revenue in fiscal year 2026?"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer"]["refused"] is False and body["untraced_numbers"] == []
    assert [cite["kind"] for cite in body["answer"]["citations"]] == ["sql"]
    assert [step["tool"] for step in body["trace"]] == ["query_financials"]


def test_ask_takes_only_a_question(tmp_path: Path) -> None:
    with agent_client(tmp_path, ScriptedClient([says()])) as c:
        response = c.post("/ask", json={"question": "NVIDIA revenue?", "ticker": "NVDA"})
    assert response.status_code == 422  # the agent picks companies itself


def test_agent_budget_error_is_a_503(tmp_path: Path) -> None:
    model = ScriptedClient([DailyBudgetExceeded("190000 used")])
    with agent_client(tmp_path, model) as c:
        response = c.post("/ask", json={"question": "NVIDIA revenue in fiscal year 2026?"})
    assert response.status_code == 503 and "budget" in response.json()["detail"]
