# API image — also runs the ETL (same deps). Build context = repo root.
FROM python:3.11-slim

WORKDIR /app

# OpenMP runtime: faiss-cpu and lightgbm both link against libgomp.so.1, which the
# slim base image does not ship.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY webapp/api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/recsys /app/recsys
COPY webapp /app/webapp

ENV PYTHONPATH=/app \
    MODELS_DIR=/app/models \
    DATA_DIR=/app/data/processed

EXPOSE 8000
CMD ["uvicorn", "webapp.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
