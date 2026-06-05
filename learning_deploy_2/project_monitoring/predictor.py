import io
import json
import zipfile
import warnings
import time

import h5py
import joblib
import numpy as np
import tensorflow as tf

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from prometheus_client import (
    Counter,
    Histogram,
    Gauge,
    generate_latest,
    CONTENT_TYPE_LATEST
)

from starlette.responses import Response

warnings.filterwarnings("ignore")

app = FastAPI(
    title="LSTM Sales Prediction API",
    version="1.0.0"
)

# =====================================================
# Paths
# =====================================================

MODEL_PATH = "../lstm_sales_prediction_model.keras"
SCALER_PATH = "../scaler.joblib"

# =====================================================
# Training Statistics
# Isi dengan statistik data training asli
# =====================================================

TRAINING_MEAN = 1000.0
TRAINING_STD = 150.0

# =====================================================
# Prometheus Metrics
# =====================================================

REQUEST_COUNT = Counter(
    "api_requests_total",
    "Total API Requests"
)

PREDICTION_COUNT = Counter(
    "prediction_requests_total",
    "Total Prediction Requests"
)

PREDICTION_LATENCY = Histogram(
    "prediction_latency_seconds",
    "Prediction Latency"
)

LAST_PREDICTION = Gauge(
    "last_prediction_value",
    "Last Prediction"
)

INPUT_MEAN = Gauge(
    "input_mean",
    "Current Input Mean"
)

INPUT_STD = Gauge(
    "input_std",
    "Current Input Std"
)

DATA_DRIFT_SCORE = Gauge(
    "data_drift_score",
    "Simple Data Drift Score"
)

PREDICTION_MEAN = Gauge(
    "prediction_mean",
    "Prediction Mean"
)

# =====================================================
# Load Model
# =====================================================

print("Loading model...")


def load_keras_model(model_path):

    with zipfile.ZipFile(model_path, "r") as zf:

        model_config = json.loads(
            zf.read("config.json")
        )

        for layer in model_config["config"]["layers"]:
            layer.get(
                "config",
                {}
            ).pop(
                "quantization_config",
                None
            )

        model = tf.keras.models.Sequential.from_config(
            model_config["config"]
        )

        weights_bytes = zf.read(
            "model.weights.h5"
        )

    with h5py.File(
        io.BytesIO(weights_bytes),
        "r"
    ) as wf:

        lstm_w = wf["layers"]["lstm"]["cell"]["vars"]["0"][()]
        lstm_rw = wf["layers"]["lstm"]["cell"]["vars"]["1"][()]
        lstm_b = wf["layers"]["lstm"]["cell"]["vars"]["2"][()]

        dense_w = wf["layers"]["dense"]["vars"]["0"][()]
        dense_b = wf["layers"]["dense"]["vars"]["1"][()]

    model.layers[0].set_weights(
        [
            lstm_w,
            lstm_rw,
            lstm_b
        ]
    )

    model.layers[1].set_weights(
        [
            dense_w,
            dense_b
        ]
    )

    return model


model = load_keras_model(
    MODEL_PATH
)

print("Loading scaler...")

scaler = joblib.load(
    SCALER_PATH
)

print("Ready")

# =====================================================
# Request Schema
# =====================================================

class PredictionRequest(BaseModel):

    historical_sales_values: list[float] = Field(
        ...,
        min_length=13,
        max_length=13
    )

# =====================================================
# Middleware
# =====================================================

@app.middleware("http")
async def metrics_middleware(
    request,
    call_next
):

    REQUEST_COUNT.inc()

    response = await call_next(
        request
    )

    return response

# =====================================================
# Health Check
# =====================================================

@app.get("/")
def health():

    return {
        "status": "ok"
    }

# =====================================================
# Metrics Endpoint
# =====================================================

@app.get("/metrics")
def metrics():

    return Response(
        generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )

# =====================================================
# Predict
# =====================================================

@app.post("/predict")
def predict(
    request: PredictionRequest
):

    start_time = time.time()

    try:

        PREDICTION_COUNT.inc()

        values = [
            float(x)
            for x in request.historical_sales_values
        ]

        # =========================================
        # Data Drift Monitoring
        # =========================================

        current_mean = np.mean(
            values
        )

        current_std = np.std(
            values
        )

        INPUT_MEAN.set(
            current_mean
        )

        INPUT_STD.set(
            current_std
        )

        drift_score = abs(
            current_mean -
            TRAINING_MEAN
        ) / TRAINING_STD

        DATA_DRIFT_SCORE.set(
            drift_score
        )

        # =========================================
        # Feature Engineering
        # =========================================

        lag_features = []

        for i in range(
            1,
            13
        ):
            lag_features.append(
                values[13 - i]
                -
                values[13 - i - 1]
            )

        previous_actual_sale = (
            values[-1]
        )

        input_for_scaler = np.array(
            [0] + lag_features
        ).reshape(
            1,
            -1
        )

        scaled_input = (
            scaler.transform(
                input_for_scaler
            )
        )

        scaled_lag_features = (
            scaled_input[:, 1:]
        )

        X_input = (
            scaled_lag_features
            .reshape(
                1,
                1,
                12
            )
        )

        scaled_diff_prediction = (
            model.predict(
                X_input,
                verbose=0
            )
        )

        inverse_input = np.concatenate(
            [
                scaled_diff_prediction.reshape(
                    1,
                    1
                ),
                scaled_lag_features
            ],
            axis=1
        )

        unscaled = (
            scaler.inverse_transform(
                inverse_input
            )
        )

        predicted_diff = (
            unscaled[0, 0]
        )

        final_prediction = (
            previous_actual_sale
            +
            predicted_diff
        )

        final_prediction = round(
            float(
                final_prediction
            )
        )

        # =========================================
        # Prediction Monitoring
        # =========================================

        LAST_PREDICTION.set(
            final_prediction
        )

        PREDICTION_MEAN.set(
            final_prediction
        )

        latency = (
            time.time()
            -
            start_time
        )

        PREDICTION_LATENCY.observe(
            latency
        )

        return {
            "predicted_sales":
            final_prediction,
            "data_drift_score":
            round(
                drift_score,
                4
            )
        }

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )