import io
import json
import zipfile
import subprocess
import numpy as np
import pandas as pd
import joblib
import tensorflow as tf
import time
import threading
import shutil
import webbrowser
import os
import h5py

from fastapi import FastAPI
from pydantic import BaseModel, Field
from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
    generate_latest,
    CONTENT_TYPE_LATEST
)
from starlette.responses import Response

from utils import compute_psi, compute_kl


# ======================
# APP
# ======================
app = FastAPI()


# ======================
# CONFIG
# ======================
DATA_PATH = "input/sales.csv"
MODEL_PATH = "lstm_sales_prediction_model.keras"
SCALER_PATH = "scaler.joblib"

PSI_THRESHOLD = 0.2
KL_THRESHOLD = 0.5


# ======================
# PROMETHEUS METRICS
# ======================
REQ = Counter("api_requests_total", "Total Requests")
PRED = Counter("prediction_total", "Total Predictions")

MODEL_MAE = Gauge("model_mae", "Model MAE")
MODEL_RMSE = Gauge("model_rmse", "Model RMSE")
MODEL_MAPE = Gauge("model_mape", "Model MAPE")
MODEL_R2 = Gauge("model_r2", "Model R2")

PSI_METRIC = Gauge("psi_score", "PSI score")
KL_METRIC = Gauge("kl_divergence", "KL divergence")

LATENCY = Histogram("prediction_latency_seconds", "Latency")


# ======================
# START PROMETHEUS + GRAFANA
# ======================
def start_monitoring_stack():

    repo_root = os.path.abspath(os.path.dirname(__file__))
    pm_dir = os.path.join(repo_root, "project_monitoring")

    prometheus_bin = shutil.which("prometheus")
    grafana_bin = shutil.which("grafana-server")

    # ---- PROMETHEUS ----
    if prometheus_bin:
        try:
            print("🚀 Starting Prometheus...")
            subprocess.Popen(
                [prometheus_bin, "--config.file=prometheus.yml"],
                cwd=pm_dir
            )
        except Exception as e:
            print("❌ Prometheus failed:", e)
    else:
        print("⚠ Prometheus not found in PATH")

    # ---- GRAFANA ----
    if grafana_bin:
        try:
            print("🚀 Starting Grafana...")
            subprocess.Popen(
                [grafana_bin, "server"],
                cwd=pm_dir
            )

            # auto open browser
            webbrowser.open("http://localhost:3000")

        except Exception as e:
            print("❌ Grafana failed:", e)
    else:
        print("⚠ Grafana not found in PATH")


def ensure_monitoring_started():
    t = threading.Thread(target=start_monitoring_stack, daemon=True)
    t.start()


# ======================
# MODEL LOAD
# ======================
def load_model():

    with zipfile.ZipFile(MODEL_PATH, "r") as zf:

        config = json.loads(zf.read("config.json"))

        for layer in config["config"]["layers"]:
            layer.get("config", {}).pop("quantization_config", None)

        model = tf.keras.Sequential.from_config(config["config"])

        weights = zf.read("model.weights.h5")

    with h5py.File(io.BytesIO(weights), "r") as wf:

        model.layers[0].set_weights([
            wf["layers"]["lstm"]["cell"]["vars"]["0"][()],
            wf["layers"]["lstm"]["cell"]["vars"]["1"][()],
            wf["layers"]["lstm"]["cell"]["vars"]["2"][()]
        ])

        model.layers[1].set_weights([
            wf["layers"]["dense"]["vars"]["0"][()],
            wf["layers"]["dense"]["vars"]["1"][()]
        ])

    return model


model = load_model()
scaler = joblib.load(SCALER_PATH)


# ======================
# LOAD METRICS FILE (OPTIONAL)
# ======================
def load_model_metrics():

    if not os.path.exists("model_metrics.prom"):
        return

    with open("model_metrics.prom") as f:
        for line in f:
            k, v = line.strip().split()
            v = float(v)

            if k == "model_mae":
                MODEL_MAE.set(v)
            elif k == "model_rmse":
                MODEL_RMSE.set(v)
            elif k == "model_mape":
                MODEL_MAPE.set(v)
            elif k == "model_r2":
                MODEL_R2.set(v)


load_model_metrics()


# ======================
# REQUEST SCHEMA
# ======================
class Req(BaseModel):
    historical_sales_values: list[float] = Field(..., min_length=13, max_length=13)


# ======================
# DRIFT CHECK + RETRAIN
# ======================
def drift_check():

    if not os.path.exists(DATA_PATH):
        return

    df = pd.read_csv(DATA_PATH)

    sales = (
        df["sales"].values
        if "sales" in df.columns
        else df.select_dtypes(include="number").iloc[:, 0].values
    )

    split = int(len(sales) * 0.7)

    train = sales[:split]
    recent = sales[split:]

    psi = compute_psi(train, recent)
    kl = compute_kl(train, recent)

    PSI_METRIC.set(psi)
    KL_METRIC.set(kl)

    print(f"📊 PSI={psi:.4f} KL={kl:.4f}")

    if psi > PSI_THRESHOLD or kl > KL_THRESHOLD:
        print("⚠ DRIFT DETECTED → retraining")

        subprocess.run(["python", "train.py"])

        global model, scaler
        model = load_model()
        scaler = joblib.load(SCALER_PATH)


# ======================
# API
# ======================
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

    values = np.array(req.historical_sales_values)

    diffs = [values[i + 1] - values[i] for i in range(12)]
    X = np.array(diffs).reshape(1, 1, 12)

    pred = model.predict(X, verbose=0)[0][0]

    LATENCY.observe(time.time() - start)

    return {
        "prediction": float(values[-1] + pred)
    }


# ======================
# START MONITORING + APP
# ======================
ensure_monitoring_started()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)