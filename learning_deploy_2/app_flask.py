import io
import os
import json
import zipfile
import tempfile
import warnings
import numpy as np
import joblib
import h5py

from flask import Flask, request, jsonify

warnings.filterwarnings(
    "ignore",
    message=r".*urllib3 v2 only supports OpenSSL 1\.1\.1\+.*",
)

import tensorflow as tf

app = Flask(__name__)

MODEL_PATH = "lstm_sales_prediction_model.keras"
SCALER_PATH = "scaler.joblib"

print("Loading model...")


def load_keras_model(model_path):

    with zipfile.ZipFile(model_path, "r") as zf:

        model_config = json.loads(
            zf.read("config.json")
        )

        if model_config.get("class_name") != "Sequential":
            raise ValueError(
                "Only Sequential .keras models are supported."
            )

        for layer in model_config["config"]["layers"]:
            layer.get("config", {}).pop("quantization_config", None)

        model = tf.keras.models.Sequential.from_config(
            model_config["config"]
        )

        weights_bytes = zf.read("model.weights.h5")

    with h5py.File(io.BytesIO(weights_bytes), "r") as wf:
        lstm_w = wf["layers"]["lstm"]["cell"]["vars"]["0"][()]
        lstm_rw = wf["layers"]["lstm"]["cell"]["vars"]["1"][()]
        lstm_b = wf["layers"]["lstm"]["cell"]["vars"]["2"][()]

        dense_w = wf["layers"]["dense"]["vars"]["0"][()]
        dense_b = wf["layers"]["dense"]["vars"]["1"][()]

    model.layers[0].set_weights([lstm_w, lstm_rw, lstm_b])
    model.layers[1].set_weights([dense_w, dense_b])

    return model


model = load_keras_model(
    MODEL_PATH
)

scaler = joblib.load(
    SCALER_PATH
)

print("Ready")


@app.route("/", methods=["GET"])
def health():

    return jsonify({
        "status": "ok",
        "framework": "Flask"
    })


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(
        silent=True
    )

    if not data:
        return jsonify({
            "error": "Please send JSON"
        }), 400

    values = data.get(
        "historical_sales_values"
    )

    if values is None:
        return jsonify({
            "error": "Missing historical_sales_values"
        }), 400

    if len(values) != 13:
        return jsonify({
            "error": "Need exactly 13 values"
        }), 400

    try:

        values = [
            float(x)
            for x in values
        ]

        lag_features = []

        for i in range(1, 13):

            lag_features.append(
                values[13 - i]
                - values[13 - i - 1]
            )

        previous_actual_sale = values[-1]

        input_for_scaler = np.array(
            [0] + lag_features
        ).reshape(1, -1)

        scaled_input = scaler.transform(
            input_for_scaler
        )

        scaled_lag_features = (
            scaled_input[:, 1:]
        )

        X_input = (
            scaled_lag_features
            .reshape(1, 1, 12)
        )

        scaled_diff_prediction = (
            model.predict(
                X_input,
                verbose=0
            )
        )

        inverse_input = np.concatenate(
            [
                scaled_diff_prediction.reshape(1, 1),
                scaled_lag_features
            ],
            axis=1
        )

        unscaled = scaler.inverse_transform(
            inverse_input
        )

        predicted_diff = (
            unscaled[0, 0]
        )

        final_prediction = (
            previous_actual_sale
            + predicted_diff
        )

        return jsonify({
            "predicted_sales": round(
                float(final_prediction)
            )
        })

    except Exception as e:

        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5002,
        debug=False,
        threaded=True,
        use_reloader=False
    )