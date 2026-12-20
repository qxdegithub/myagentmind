FROM python:3.11-slim

ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PORT=8000 \
    DATA_DIR=/app/data \
    WORKMIND_DB_PATH=/app/data/workmind.db

WORKDIR /app

COPY requirements.txt ./
RUN pip install \
    --no-cache-dir \
    --prefer-binary \
    --retries 5 \
    --timeout 120 \
    --index-url "${PIP_INDEX_URL}" \
    -r requirements.txt

COPY app ./app

RUN mkdir -p /app/data
VOLUME ["/app/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/live')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
