# syntax=docker/dockerfile:1

FROM node:24-bookworm-slim AS web
WORKDIR /web
COPY package.json package-lock.json ./
RUN npm ci
COPY index.html tsconfig.json vite.config.js ./
COPY web ./web
RUN npm run build

FROM python:3.11-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    WEATHER=off \
    SIM_SPEED=1 \
    PORT=8000
WORKDIR /app

RUN useradd --create-home --shell /usr/sbin/nologin app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY genie ./genie
COPY migrations ./migrations
COPY scripts ./scripts
COPY evaluate.py alembic.ini ./
COPY --from=web /web/dist ./dist
# Fetch the pinned challenge dataset during the build and verify its SHA-256.
RUN python scripts/dataset.py && chown -R app:app /app

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('PORT','8000') + '/api/health', timeout=3)"
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn genie.app:app --host 0.0.0.0 --port ${PORT:-8000} --no-access-log"]
