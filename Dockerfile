FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PROXY_HOST=0.0.0.0 \
    PROXY_PORT=8000 \
    SHADOW_MODE=true \
    FAIL_OPEN=true \
    CALL_LOG_PATH=/app/logs/calls.jsonl

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY config.py ./
COPY proxy ./proxy
COPY dashboard ./dashboard
COPY mock_providers ./mock_providers
COPY scripts ./scripts

RUN mkdir -p /app/logs /app/reports \
    && useradd --create-home --shell /bin/sh argus \
    && chown -R argus:argus /app

USER argus

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"

CMD ["uvicorn", "proxy.main:app", "--host", "0.0.0.0", "--port", "8000"]
