# Base image: Python 3.11 slim for fast, reliable Linux wheels (ChromaDB, PyMuPDF, FastAPI)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install Python dependencies first for better Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code, evaluation script, PDF, and pre-extracted JSON caches
# (Sensitive .env, .venv, and local chroma_db/PNGs are excluded via .dockerignore)
COPY app/ ./app/
COPY scripts/ ./scripts/
COPY Book_pdf/ ./Book_pdf/
COPY artifacts/ ./artifacts/

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
