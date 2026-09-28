FROM python:3.11-slim

WORKDIR /app

# System deps kept minimal: this image runs the default offline backends
# (tfidf encoder, template generator, lexical reranker) with no GPU and no
# external model downloads.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY enterprise_rag/ enterprise_rag/
COPY data/ data/

ENV PYTHONUNBUFFERED=1

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "enterprise_rag.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
