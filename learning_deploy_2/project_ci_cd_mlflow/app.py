import os
import time
import joblib
import pandas as pd
import subprocess
import threading
import sys
import shutil
import socket
import webbrowser

from fastapi import FastAPI
from pydantic import BaseModel

from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST,
    REGISTRY
)

from starlette.responses import Response

from train.trainer import train_model


# =========================
# CONFIG
# =========================
MODEL_PATH = "model.joblib"
DATA_PATH = "input/sales.csv"

PROMETHEUS_YML = "prometheus.yml"

app = FastAPI()
model = None


# =========================
# METRICS (PROMETHEUS) - create safely to avoid duplicates on reload
# =========================
def _safe_metric(name, ctor, *args, **kwargs):
    try:
        return ctor(name, *args, **kwargs)
    except ValueError:
        # already registered
        return REGISTRY._names_to_collectors[name]


REQ = _safe_metric("api_requests_total", Counter, "Total Requests")
PRED = _safe_metric("prediction_total", Counter, "Total Predictions")
LATENCY = _safe_metric("prediction_latency_seconds", Histogram, "Latency")

DRIFT_SCORE = _safe_metric("drift_score", Gauge, "Drift score")
MODEL_MAE = _safe_metric("model_mae", Gauge, "MAE")
MODEL_RMSE = _safe_metric("model_rmse", Gauge, "RMSE")
MODEL_R2 = _safe_metric("model_r2", Gauge, "R2")


# =========================
# START PROMETHEUS + GRAFANA
# =========================
def start_prometheus():
    try:
        print("🚀 Starting Prometheus...")

        subprocess.Popen([
             "prometheus",
            "--config.file=prometheus.yml"
        ])


    except Exception as e:
        print("❌ Prometheus failed:", e)


def start_grafana():
    try:
        print("🚀 Starting Grafana...")

        subprocess.Popen([
             "grafana",
            "server",
            "--homepath",
            "/opt/homebrew/share/grafana"
        ])

    except Exception as e:
        print("❌ Grafana failed:", e)


def start_monitoring():
    threading.Thread(target=start_prometheus, daemon=True).start()
    threading.Thread(target=start_grafana, daemon=True).start()


def start_mlflow_ui():
    """Start MLflow UI in background. Prefer port 5000, fall back if in use."""
    try:
        print("🚀 Starting MLflow UI...")

        def _find_free_port(preferred=5000):
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                s.bind(("0.0.0.0", preferred))
                port = preferred
            except OSError:
                s.close()
                s2 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s2.bind(("0.0.0.0", 0))
                port = s2.getsockname()[1]
                s2.close()
            else:
                s.close()
            return port

        port = _find_free_port(5000)

        # prefer invoking via python -m mlflow to use current env
        cmd = [sys.executable, "-m", "mlflow", "ui", "--backend-store-uri", "./mlruns", "--port", str(port)]

        subprocess.Popen(cmd, cwd=os.path.dirname(__file__))

        webbrowser.open(f"http://localhost:{port}")
        print(f"✅ MLflow UI started at http://localhost:{port}")
    except Exception as e:
        print("❌ MLflow UI failed:", e)


# =========================
# LOAD / TRAIN MODEL
# =========================
def load_model():

    global model

    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print("📦 Model loaded")
    else:
        print("⚠ No model → training with GridSearch")
        model, mae, rmse, r2 = train_model()

        MODEL_MAE.set(mae)
        MODEL_RMSE.set(rmse)
        MODEL_R2.set(r2)


load_model()


# =========================
# REQUEST MODEL
# =========================
class Req(BaseModel):
    store: str
    item: str


# =========================
# DRIFT CHECK
# =========================
def drift_check():

    df = pd.read_csv(DATA_PATH)
    sales = df["sales"].values

    split = int(len(sales) * 0.7)

    train = sales[:split]
    recent = sales[split:]

    drift = abs(train.mean() - recent.mean()) / (train.std() + 1e-8)

    DRIFT_SCORE.set(drift)

    if drift > 0.2:
        print("⚠ DRIFT DETECTED → retraining")

        global model
        model, mae, rmse, r2 = train_model()

        MODEL_MAE.set(mae)
        MODEL_RMSE.set(rmse)
        MODEL_R2.set(r2)


# =========================
# FASTAPI ENDPOINTS
# =========================
@app.get("/")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
def predict(req: Req):

    REQ.inc()
    PRED.inc()

    start = time.time()

    drift_check()

    X = pd.DataFrame([{
        "store": req.store,
        "item": req.item
    }])

    pred = model.predict(X)[0]

    LATENCY.observe(time.time() - start)

    return {
        "prediction": float(pred)
    }


# =========================
# START EVERYTHING
# =========================
if __name__ == "__main__":

    import uvicorn

    # start monitoring stack first
    start_monitoring()

    # start MLflow UI in background
    threading.Thread(target=start_mlflow_ui, daemon=True).start()

    print("🚀 API starting...")

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=False
    )