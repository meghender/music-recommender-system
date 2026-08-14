# Multi-stage build.
# The original used `FROM python:3.12` (~1 GB base), installed ~200 packages,
# ran as root, and had no healthcheck. This builds wheels in a throwaway stage
# and ships only the runtime layer.

# ---------- build stage ----------
FROM python:3.12-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY requirements.txt .
RUN pip wheel --no-cache-dir --wheel-dir /wheels -r requirements.txt


# ---------- runtime stage ----------
FROM python:3.12-slim AS runtime

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/app/src \
    STREAMLIT_SERVER_PORT=8000 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Run as an unprivileged user rather than root.
RUN useradd --create-home --uid 10001 appuser

WORKDIR /app

COPY --from=builder /wheels /wheels
COPY requirements.txt .
RUN pip install --no-cache-dir --no-index --find-links=/wheels -r requirements.txt \
    && rm -rf /wheels

COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser app/ ./app/
COPY --chown=appuser:appuser scripts/ ./scripts/

# The deploy-safe subset (item-level artifacts + sampled demo pool, built by
# scripts/make_servepack.py) is copied in below rather than downloaded from a
# remote at container start — it's small enough (a few MB) that baking it in
# is simpler than adding a fetch step.
COPY --chown=appuser:appuser data/ ./data/
COPY --chown=appuser:appuser artifacts/ ./artifacts/
COPY --chown=appuser:appuser reports/ ./reports/

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request,sys; \
        sys.exit(0 if urllib.request.urlopen('http://localhost:8000/_stcore/health', timeout=4).status==200 else 1)"

CMD ["streamlit", "run", "app/app.py"]
