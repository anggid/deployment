import os
import json
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

MODELS_DIR = "models"

def get_deployed_model():
    for folder in os.listdir(MODELS_DIR):
        meta_file = os.path.join(MODELS_DIR, folder, "metadata.json")
        if os.path.exists(meta_file):
            with open(meta_file, "r") as f:
                meta = json.load(f)

            # kalau list → ambil entri terakhir
            if isinstance(meta, list):
                meta = meta[-1]

            if meta.get("status") == "deployed":
                return os.path.join(MODELS_DIR, folder, meta["model_file"]), folder

    return None, None

def predict(features: dict):
    # Dapatkan model path + folder
    model_path, model_folder = get_deployed_model()
    if not model_path:
        raise FileNotFoundError("No deployed model found")

    # Load model
    model = joblib.load(model_path)
    final_estimator = model.best_estimator_ if hasattr(model, "best_estimator_") else model

    # Load feature map (feature_names.json)
    feat_names_path = os.path.join(MODELS_DIR, model_folder, "feature_names.json")
    if not os.path.exists(feat_names_path):
        raise FileNotFoundError("feature_names.json not found in model folder")
    with open(feat_names_path, "r") as f:
        feature_names = json.load(f)

    # Load encoder (jika ada)
    encoder_path = os.path.join(MODELS_DIR, model_folder, "encoder.pkl")
    encoder = joblib.load(encoder_path) if os.path.exists(encoder_path) else None

    # Buat DataFrame dari input user
    X_raw = pd.DataFrame([features])

    # Cari apakah ada kolom kategorikal di input request
    cat_cols = X_raw.select_dtypes(include=["object"]).columns.tolist()

    if encoder and cat_cols:
        # Hanya encode kolom kategorikal kalau memang ada
        X_enc = encoder.transform(X_raw)

        # Bisa jadi numpy array → bungkus jadi DataFrame
        if isinstance(X_enc, np.ndarray):
            X_enc = pd.DataFrame(X_enc, columns=encoder.get_feature_names_out())
        else:
            X_enc = pd.DataFrame(X_enc)

        X = X_enc
    else:
        # Kalau semua numeric, biarkan apa adanya
        X = X_raw.copy()

    # Reindex → paksa kolom sesuai feature map dari training
    X = X.reindex(columns=feature_names, fill_value=0)

    # Pastikan numeric
    X = X.astype(np.float32)

    # Inference
    if model_path.endswith(".tflite"):
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        input_details = interpreter.get_input_details()
        output_details = interpreter.get_output_details()
        input_data = np.array(X, dtype=np.float32)
        interpreter.set_tensor(input_details[0]['index'], input_data)
        interpreter.invoke()
        proba = interpreter.get_tensor(output_details[0]['index'])[0][0]
        pred = int(proba > 0.5)
        return {
            "prediction": pred,
            "probabilities": {"0": 1 - float(proba), "1": float(proba)}
        }
    else:
        proba = model.predict_proba(X)[0]
        pred = int(model.predict(X)[0])
        return {
            "prediction": pred,
            "probabilities": {"0": float(proba[0]), "1": float(proba[1])}
        }
