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

CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port 8000 --workers 1"]
