FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*

RUN pip install uv

COPY pyproject.toml uv.lock ./
COPY src/ src/

RUN uv pip install --system ".[dev]" --no-cache-dir

COPY data/processed/ data/processed/
COPY models/ models/

EXPOSE 8080

ENV PORT=8080
ENV APP_ROOT=/app

CMD ["uvicorn", "wands.serving.app:app", "--host", "0.0.0.0", "--port", "8080", "--timeout-keep-alive", "300"]
