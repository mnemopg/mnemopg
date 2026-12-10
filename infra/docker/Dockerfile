FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.12.13 /uv /usr/local/bin/uv

ENV UV_BYTECODE=1 \
  UV_LINK_MODE=copy \
  UV_PYTHON_DOWNLOADS=never

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
  uv sync --locked --no-dev --no-install-project

COPY src ./src
COPY README.md ./
COPY alembic.ini ./
COPY alembic ./alembic

RUN --mount=type=cache,target=/root/.cache/uv \
  uv sync --locked --no-dev

FROM python:3.12-slim AS runtime

RUN apt-get update \
  && apt-get install -y --no-install-recommends libmagic1 \
  && rm -rf /var/lib/apt/lists/*

ENV PATH="/app/.venv/bin:$PATH" \
  PYTHONBUFFERED=1 \
  PYTHONDONTWRITEBYTECODE=1

RUN useradd --create-home --uid 10002 app 

WORKDIR /app 

COPY --from=builder --chown=app:app /app /app 

USER app 

EXPOSE 8000

CMD ["mnemopg"]

