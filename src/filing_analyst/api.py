"""HTTP API.

POST /ask       the agent: search, SQL and compute_ratio, an answer with chunk, SQL and ratio
                citations, plus the trace of tool steps. Takes 30 s to 3 min on the Groq free
                tier (rate-limiter waits).
POST /ask/text  the Week 2 pipeline: one search and one LLM call, passages only (cheaper).

    uv run uvicorn filing_analyst.api:app --port 8000
    curl -X POST localhost:8000/ask -H "content-type: application/json" \\
         -d '{"question": "What was NVIDIA gross margin in fiscal year 2026?"}'

The search models load once at startup (about 20 s), not on every request.
"""

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from filing_analyst.agent.graph import run_graph
from filing_analyst.agent.loop import AgentClient, AgentResult
from filing_analyst.agent.tools import ToolRunner
from filing_analyst.answer import Answer, Search, answer_question, load_default_search
from filing_analyst.config import Settings
from filing_analyst.llm import DailyBudgetExceeded, LLMClient, LLMError

Question = Field(min_length=3, max_length=500)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Question  # the agent picks the companies itself


class AskTextRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Question
    ticker: str | None = Field(default=None, max_length=10, description="e.g. NVDA")


@contextmanager
def llm_errors() -> Iterator[None]:
    """LLM problems become clear HTTP errors instead of a bare 500."""
    try:
        yield
    except DailyBudgetExceeded as err:
        raise HTTPException(503, f"daily LLM budget used up, try later: {err}") from err
    except LLMError as err:
        raise HTTPException(502, f"LLM call failed: {err}") from err


def create_app(
    search: Search | None = None,
    client: AgentClient | None = None,
    runner: ToolRunner | None = None,
) -> FastAPI:
    """Real search, LLM and tools by default; tests pass fakes instead."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings = None if search and client and runner else Settings()
        app.state.search = search or load_default_search(settings)
        app.state.client = client or LLMClient(settings)
        app.state.runner = runner or ToolRunner(app.state.search, settings.facts_db)
        yield

    app = FastAPI(title="Filing Analyst", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/ask", response_model=AgentResult)
    def ask(body: AskRequest, request: Request) -> AgentResult:
        state = request.app.state
        with llm_errors():
            return run_graph(body.question, state.client, state.runner)

    @app.post("/ask/text", response_model=Answer)
    def ask_text(body: AskTextRequest, request: Request) -> Answer:
        state = request.app.state
        with llm_errors():
            return answer_question(body.question, body.ticker, state.search, state.client)

    return app


app = create_app()
