FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ASSETS_DIR=/models

WORKDIR /app
RUN useradd -m appuser

COPY requirements.txt /app/requirements.txt
RUN pip install -U pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install -r /app/requirements.txt

COPY app.py /app/

EXPOSE 8000
USER appuser

# Model + FAISS index (~3.1 GB) are read from the /models bind mount at startup.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request, os; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('PORT', '8000') + '/health')"

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
