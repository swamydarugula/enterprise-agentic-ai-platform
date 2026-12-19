
FROM python:3.12-slim

LABEL org.opencontainers.image.title="Enterprise Agentic AI Platform"

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/app/model-cache

WORKDIR /app

COPY requirements-docker.txt .

RUN python -m pip install --upgrade pip

RUN python -m pip install \
    --index-url https://download.pytorch.org/whl/cpu \
    torch

RUN python -m pip install \
    -r requirements-docker.txt

COPY src/ ./src/
COPY docs/invoice_policy.txt ./docs/invoice_policy.txt
COPY data/sample_invoice.pdf ./data/sample_invoice.pdf
COPY .streamlit/ ./.streamlit/

RUN mkdir -p /app/model-cache

EXPOSE 8000 8501

CMD ["python", "-m", "uvicorn", "api_observed:app", "--app-dir", "src", "--host", "0.0.0.0", "--port", "8000"]
