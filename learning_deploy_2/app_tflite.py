import os
import numpy as np
import joblib
from flask import Flask, request, jsonify
import tensorflow as tf

app = Flask(__name__)

# =====================================================
# Load Model & Scaler
# =====================================================

MODEL_PATH = "lstm_sales_prediction_model.tflite" # Changed to .tflite
SCALER_PATH = "scaler.joblib"

print("Current directory:", os.getcwd())

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"TFLite model file not found: {MODEL_PATH}")

if not os.path.exists(SCALER_PATH):
    raise FileNotFoundError(f"Scaler file not found: {SCALER_PATH}")

print("Loading TFLite model...")
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
print("TFLite model loaded successfully")

# Get input and output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Loading scaler...")
scaler = joblib.load(SCALER_PATH)
print("Scaler loaded successfully")


# =====================================================
# Health Check
# =====================================================

@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "message": "LSTM Sales Prediction TFLite API is running"
    })


# =====================================================
# Prediction Endpoint
# =====================================================

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json(silent=True)

    if data is None:
        return jsonify({
            "error": "Please send JSON data"
        }), 400

    historical_sales_values = data.get("historical_sales_values")

    if historical_sales_values is None:
        return jsonify({
            "error": "Missing historical_sales_values"
        }), 400

    if not isinstance(historical_sales_values, list):
        return jsonify({
            "error": "historical_sales_values must be a list"
        }), 400

    if len(historical_sales_values) != 13:
        return jsonify({
            "error": "historical_sales_values must contain exactly 13 values"
        }), 400

    try:
        historical_sales_values = [
            float(x)
            for x in historical_sales_values
        ]

        # =====================================================
        # Generate lag features from original sales values
        # =====================================================

        lag_features = []

        for i in range(1, 13):
            lag_features.append(
                historical_sales_values[13 - i]
                - historical_sales_values[13 - i - 1]
            )

        previous_actual_sale = historical_sales_values[-1]

        # =====================================================
        # Scaling
        # =====================================================

        input_for_scaler = np.array(
            [0] + lag_features
        ).reshape(1, -1).astype(np.float32) # Cast to float32 for TFLite

        scaled_input = scaler.transform(
            input_for_scaler
        )

        scaled_lag_features_for_model = (
            scaled_input[:, 1:]
        )

        # =====================================================
        # TFLite Prediction
        # =====================================================

        # Prepare input tensor
        input_tensor = scaled_lag_features_for_model.reshape(1, 1, 12).astype(input_details[0]['dtype'])
        interpreter.set_tensor(input_details[0]['index'], input_tensor)

        # Run inference
        interpreter.invoke()

        # Get output tensor
        scaled_diff_prediction = interpreter.get_tensor(output_details[0]['index'])

        # =====================================================
        # Inverse Transform
        # =====================================================

        input_for_inverse_transform = np.concatenate(
            [
                scaled_diff_prediction.reshape(1, 1),
                scaled_lag_features_for_model
            ],
            axis=1
        ).astype(np.float32) # Cast to float32 for inverse scaling

        unscaled_prediction_all_features = (
            scaler.inverse_transform(
                input_for_inverse_transform
            )
        )

        unscaled_diff_prediction = (
            unscaled_prediction_all_features[0, 0]
        )

        # =====================================================
        # Final Sales Prediction
        # =====================================================

        final_predicted_sales = (
            previous_actual_sale
            + unscaled_diff_prediction
        )

        return jsonify({
            "predicted_sales": round(
                float(final_predicted_sales)
            )
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


# =====================================================
# Run Flask
# =====================================================

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5001))
    print(f"Starting Flask TFLite server on port {port}...")

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False,
        use_reloader=False,
        threaded=True
    )