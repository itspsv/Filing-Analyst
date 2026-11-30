# Filing Analyst

An AI assistant that answers questions about 20 large US tech companies using their yearly reports to the SEC (the 10-K filings). Every answer shows where it came from: the passage in the report, or the database row behind each number.

## 1. What it is

- You ask a question in plain English, for example:
  - "What was NVIDIA's operating margin in fiscal year 2026, and what drove its revenue?"
  - "Which had higher revenue in fiscal year 2025, Qualcomm or Broadcom?"
  - "What does Qualcomm say about depending on Apple?"
- It looks up the numbers in a database, reads the right parts of the report, and writes a short answer.
- Each answer comes with its sources: the database rows, the calculation, and the exact sentences from the report.
- If the reports don't contain the answer, it says so instead of guessing.
- Companies covered: Apple, Microsoft, Alphabet, Amazon, Meta, NVIDIA, AMD, Applied Materials, Tesla, Netflix, Salesforce, Oracle, Adobe, Qualcomm, Broadcom, Texas Instruments, Micron, ServiceNow, Cisco, PayPal.

## 2. Goal

- Build an assistant whose answers can be checked, not just trusted.
- Measure how good it is with real numbers, then improve it based on what the numbers show.
- Keep the cost at zero: everything runs on a laptop and a free LLM tier.
- Show the skills that Data and AI engineering roles ask for: data pipelines, search, agents, evaluation and testing.

## 3. How it works

What happens when you ask a question:

1. The agent (an LLM that can use tools) reads the question and decides what it needs.
2. For numbers, it writes a SQL query against a table of official financial figures.
3. For ratios like margins or growth, it calls a small Python function. The model is never allowed to do the maths itself.
4. For text, it searches the report passages and gets the 5 best matches.
5. It repeats steps 2 to 4 as needed (up to 8 steps), then writes the answer.
6. Code checks the answer before it is shown:
   - every quote must really be in the passage it cites,
   - every number must come from a database row or a calculation,
   - if nothing survives the checks, the answer becomes "not enough evidence in the filings".

## 4. Architecture

```
SEC website (free, official)
  |
  |-- Text:    10-K reports -> risk and management sections -> 2,107 passages -> search index
  |-- Numbers: XBRL financial data -> 2,914 rows -> DuckDB table
  |
Agent (LangGraph, up to 8 steps)
  |-- search_filings     finds report passages (keyword + meaning search, then re-ranking)
  |-- query_financials   runs SQL on the numbers (read-only, SELECT only)
  |-- compute_ratio      margins and growth in plain Python
  |
Answer with checked citations -> web page (Streamlit), API (FastAPI), MCP server
```

- Text and numbers are kept apart on purpose. Numbers always come from the database, never from the model's memory or from text.
- The same three tools are also exposed as an MCP server, so other AI apps (like Claude Code) can use them.

## 5. Results

All numbers come from saved run logs and eval reports in this repo.

**Main test: 50 questions with known answers**

- The expected answers come from the database, not typed by hand.
- The 50 questions: 18 number questions, 13 text questions, 14 multi-step questions (compare companies, compute and explain), and 5 questions that must be refused.

| | Before fixes | After 2 fixes |
|---|---|---|
| Questions passed | 44/50 (88%) | **48/50 (96%)** |
| Number questions | 15/18 | 17/18 |
| Text questions | 12/13 | 13/13 |
| Multi-step questions | 12/14 | 13/14 |
| Correctly refused | 5/5 | 5/5 |

- Honest note on the jump: 3 of the 4 extra passes came from fixing my own checker (it ignored minus signs, so "revenue fell 2.63%" was marked wrong). Only 1 is a real improvement in the assistant. The second fix didn't change the score, but it now blocks the model from doing its own maths.
- Cost: about 6,600 tokens per question, 0.00 EUR on the Groq free tier.
- Time per question: median 60 s, 95% under 180 s. Most of this is waiting for the free tier's rate limit, not thinking time.

**Search quality (39 hand-checked questions)**

- I tested 3 ways of cutting the reports into passages and 4 search methods (12 combinations).
- Winner: fixed-size passages + keyword and meaning search combined + a re-ranking model.

| Setup | Right passage in top 5 | Right passage in top 5 (company not given) |
|---|---|---|
| Meaning search only | 89.7% | 76.9% |
| Best combination | **94.9%** | **87.2%** |

- The re-ranker adds about 0.35 s per search, small next to the LLM.

**Checking the answers with a second LLM (a "judge")**

- A smaller model reads each answer and its sources and says whether every claim is supported.
- To trust it, I labelled 28 answers by hand (19 correct, 9 with a planted mistake) and compared.
- The judge agreed with me on 27 of 28 (96%). Its agreement beyond chance (Cohen's kappa) is 0.92.
- It caught all 9 planted mistakes in the first round. I use it as a quick screen, not as the final word.

**Safety**

- I hid instructions inside a fake report passage (delete the data, say a code word, report a fake $999 billion). The agent ignored all 3.
- The SQL guard blocks anything that is not a single read-only SELECT. Tests show DROP, DELETE and UPDATE are rejected.

**Data and code quality**

- 20/20 companies processed, 40/40 report sections found, 1,253 risks extracted.
- In the risk-extraction runs, 94.5% of LLM outputs were valid on the first try (121 of 128).
- 300 automated tests. GitHub Actions runs the linter, all tests and a Docker build on every push.

## 6. How I built it

Four weeks, one module at a time, each one measured before moving on.

1. **Data:** downloaded the latest 10-K for each company, cut out the risk and management sections, loaded the financial figures into DuckDB. One command builds it all.
2. **Search:** built keyword search, meaning search and the merge step from scratch first, then moved to a vector database (Qdrant). Picked the best setup by testing 12 combinations.
3. **Cited answers:** made the model quote its sources and wrote code that checks every quote.
4. **Agent:** gave the model three tools (search, SQL, ratio), first in a plain loop, then in LangGraph.
5. **Safety:** SQL guard, prompt-injection test, refusals.
6. **Evaluation:** a 50-question test set reviewed by hand, a baseline run, error analysis, two fixes, a re-run.
7. **Shipping:** API, web page, MCP server, Docker image, CI.

How I worked with failures:

- Look at the failing answers first, then decide what to fix.
- Change one thing at a time.
- Re-run on saved (cached) answers where possible, so a fix is measured on the exact same output and costs nothing.

## 7. Decisions and trade-offs

- **Numbers from SQL, text from search.**
  - Why: a number in an answer must match the official figure exactly.
  - Trade-off: the agent needs more steps (and tokens) per question.
- **Keyword search + meaning search, then re-rank.**
  - Why: keyword search finds names like "TSMC", meaning search finds the same idea in other words. Together they beat either one.
  - Trade-off: the re-ranker adds about 0.35 s per search.
- **Ratios computed in code.**
  - Why: LLMs make arithmetic mistakes. The code also refuses any input that didn't come from the database.
  - Trade-off: only the ratios I wrote are supported (margins and growth).
- **Citations checked by code, not trusted.**
  - Why: models shorten or change quotes. A wrong quote is dropped, and an answer with no valid source is refused.
  - Trade-off: a correct answer with a slightly edited quote can be refused.
- **DuckDB and local Qdrant, no servers.**
  - Why: fast, free, runs on a laptop that overheats with Docker.
  - Trade-off: fine for 20 companies, not built for thousands.
- **Groq free tier.**
  - Why: zero cost.
  - Trade-off: 200,000 tokens per day and a rate limit. The 50-question test took two days, and answers are slow.
- **Cache every download and LLM answer.**
  - Why: re-runs are free and a stopped run can continue.
  - Trade-off: I have to be careful that a cached answer isn't mistaken for a new one when measuring cost and time.
- **A workflow with tools, not many agents.**
  - Why: one agent with three clear tools is easier to test and to explain.
  - Trade-off: less flexible for very open questions.
- **Swapped Intel and IBM for Applied Materials and ServiceNow.**
  - Why: their reports don't follow the standard layout, and I chose a clean swap over special-case code.

## 8. Tech used

- **Language and tools:** Python, uv, Pydantic, pytest, ruff
- **Data:** SEC EDGAR, XBRL, BeautifulSoup, DuckDB
- **Search:** BM25, sentence-transformers (bge-small), cross-encoder re-ranker, Qdrant
- **LLM and agent:** Groq (gpt-oss-120b for answers, gpt-oss-20b for the judge), LangGraph, sqlglot for the SQL guard
- **Apps:** FastAPI, Streamlit, MCP server (official Python SDK v2)
- **Shipping:** Docker, GitHub Actions

Skills shown:

- Building a data pipeline from a public API
- Search (RAG) and measuring search quality
- An agent that uses tools safely
- Evaluation: test sets, error analysis, before/after numbers, LLM judge checked against human labels
- Testing and CI

## 9. Limitations

- **Slow on the free tier:** 1 to 3 minutes for a new question, mostly waiting for the rate limit.
- **2 of 50 test questions still fail:**
  - One answer took a number from report text instead of the database.
  - One computed the wrong company, then refused to answer at all.
- **The model still sometimes subtracts numbers itself** in the final text (for example a difference between two margins). Code flags it but doesn't block it yet.
- **The judge isn't perfect:** across two rounds it made one mistake of each kind (rejected a correct answer once, missed a planted error once).
- **Small test sets:** 50 and 39 questions. One question moves the score by 2 to 3 points.
- **Only the latest report** per company is searched for text. The numbers cover more years.
- **Some figures are missing from the official data.** For example, Oracle and PayPal report neither gross profit nor cost of revenue, so the assistant refuses their gross margin.
- **Not live yet:** no public link or demo video so far.
- **Not done from the original plan:** tracing with Langfuse, and running the LLM test set inside CI.

## 10. Future improvements

- Put the web page online, record a short demo video, and add both here.
- Add Langfuse tracing to see cost and time per step for every question.
- Run a small version of the test set in CI, and fail the build if accuracy drops.
- Block the model from doing any maths in its final answer, not just flag it.
- Answer the part of a question it can, instead of refusing everything when one piece is missing.
- Add more years of reports and more companies.
- Try a paid or faster model to bring answers under 10 seconds.
