# Adapted from the team's codex/cp4-docker (PR #26).
# Trixie is used for compatibility with the pinned Linux llama.cpp binaries.
FROM python:3.12-slim-trixie

COPY --from=ghcr.io/astral-sh/uv:0.13.15 /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH" \
    YEARPROJ_CACHE=/var/lib/yearproj

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates libgomp1 libstdc++6 libssl3t64 libzstd1 zlib1g \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 rag \
    && install -d -o rag -g rag /var/lib/yearproj

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

COPY README.md ./
COPY src/yearproj/ src/yearproj/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

COPY alembic.ini ./
COPY alembic/ alembic/
COPY scripts/run_api_demo.py scripts/run_llama_container.py scripts/

USER rag
EXPOSE 8000
CMD ["sh", "-c", "alembic upgrade head && yearproj --prepare && exec uvicorn yearproj.api.main:app --host 0.0.0.0 --port 8000"]
