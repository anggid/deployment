FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir mlflow==2.9.1

ARG MLFLOW_PORT=5001
ENV MLFLOW_PORT=${MLFLOW_PORT}

EXPOSE ${MLFLOW_PORT}

# pakai shell form, supaya $MLFLOW_PORT di-expand
CMD mlflow server \
    --backend-store-uri file:/app/mlruns \
    --default-artifact-root /app/mlruns \
    --host 0.0.0.0 \
    --port $MLFLOW_PORT
