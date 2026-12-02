FROM python:3.11-slim

# INSTALL_ML=1 adds sentence-transformers + CPU-only torch (the local encoder and the
# cross-encoder reranker). Off by default so the base image stays small and offline-capable.
ARG INSTALL_ML=0

WORKDIR /app

COPY requirements.txt requirements-ml.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && if [ "$INSTALL_ML" = "1" ]; then \
         pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
         && pip install --no-cache-dir -r requirements-ml.txt; \
       fi

COPY enterprise_rag/ enterprise_rag/
COPY data/ data/

# Run as an unprivileged user. /app/.index (SQLite history + document store) and the
# Hugging Face model cache are the only places the process writes.
RUN useradd --create-home --uid 10001 rag \
    && mkdir -p /app/.index /home/rag/.cache/huggingface \
    && chown -R rag:rag /app /home/rag
USER rag

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/home/rag/.cache/huggingface

EXPOSE 8000

# Liveness only; orchestrators should use /ready (it checks the database) for readiness.
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "enterprise_rag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
