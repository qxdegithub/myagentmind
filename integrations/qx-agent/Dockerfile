FROM python:3.13-slim

ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    QX_OFFLINE_FACTS=1 \
    AGENT_USE_LOCAL_FACTS_ONLY=1 \
    WORKMIND_DB_PATH=/app/data/workmind.db \
    ECOMMERCE_BASE_URL=http://qx-ecommerce:8081

WORKDIR /app
COPY requirements.txt ./
RUN pip install \
    --no-cache-dir \
    --prefer-binary \
    --retries 5 \
    --timeout 120 \
    --index-url "${PIP_INDEX_URL}" \
    -r requirements.txt

COPY agent ./agent
WORKDIR /app/agent

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
