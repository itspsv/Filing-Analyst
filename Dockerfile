# Filing Analyst API: FastAPI + retrieval models on CPU. Secrets are passed at run time,
# never baked in:
#   docker build -t filing-analyst .
#   docker run -p 8000:8000 -e LLM_API_KEY=... -e SEC_USER_AGENT="Name email@example.com" filing-analyst
FROM python:3.12.15-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    HF_HOME=/app/models \
    PATH="/app/.venv/bin:$PATH"

RUN pip install --no-cache-dir uv==0.10.6 && useradd --create-home app
WORKDIR /app

# Dependencies first: this layer is reused until pyproject.toml or uv.lock changes.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Download both retrieval models now, so the container starts without internet access.
COPY src ./src
RUN uv sync --frozen --no-dev \
    && python -c "from filing_analyst.retrieval.dense import load_embedder; \
from filing_analyst.retrieval.rerank import load_reranker; load_embedder(); load_reranker()"

# The 4 runtime data files. The app writes its LLM cache and run log next to them.
COPY data ./data
RUN chown -R app:app /app/data

ENV HF_HUB_OFFLINE=1
USER app
EXPOSE 8000
CMD ["sh", "-c", "uvicorn --factory filing_analyst.api:create_app --host 0.0.0.0 --port ${PORT:-8000}"]
