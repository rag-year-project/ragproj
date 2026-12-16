FROM python:3.12.14-slim-bookworm@sha256:392307d22300de8b5986851a12d9176dfc0fc073e65bf6523ebd7dcbeb23564e

COPY --from=ghcr.io/astral-sh/uv:0.12.17@sha256:10787c682e4184e4f290de1171fd4703dc63de99221f10fe1c99002ce7fa9acc /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/app/.venv/bin:$PATH" \
    YEARPROJ_CACHE=/var/lib/yearproj

RUN useradd --create-home --uid 10001 rag \
    && install -d -o rag -g rag /var/lib/yearproj

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev --no-install-project

COPY README.md ./
COPY src/yearproj/ src/yearproj/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-dev

USER rag
CMD ["yearproj", "--interactive"]
