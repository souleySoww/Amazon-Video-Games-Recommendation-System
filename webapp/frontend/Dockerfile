# Streamlit frontend image. Build context = repo root.
FROM python:3.11-slim

WORKDIR /app
COPY webapp/frontend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY webapp/frontend /app/frontend

EXPOSE 8501
CMD ["streamlit", "run", "frontend/app.py", \
     "--server.port=8501", "--server.address=0.0.0.0"]
