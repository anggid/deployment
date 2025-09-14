import os, joblib, json, datetime
import pandas as pd
import numpy as np
import mlflow
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from scipy.stats import randint
import tensorflow as tf
from tensorflow import keras
import tensorflow_model_optimization as tfmot
from category_encoders import BinaryEncoder

MODELS_DIR = "models"
DATA_DIR = "data/train"
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

mlflow.set_experiment("classification_models")

# -------------------- SAVE MODEL --------------------
def save_model_with_metadata(model, model_name, model_type, model_ext):
    model_folder = os.path.join(MODELS_DIR, model_name)

    os.makedirs(model_folder, exist_ok=True)

    model_file = f"{model_type}_model.{model_ext}"
    model_path = os.path.join(model_folder, model_file)

    if model_type == "ann":
        model_for_export = tfmot.sparsity.keras.strip_pruning(model)
        converter = tf.lite.TFLiteConverter.from_keras_model(model_for_export)
        tflite_model = converter.convert()
        with open(model_path, "wb") as f:
            f.write(tflite_model)
    else:
        joblib.dump(model, model_path)

    metadata = {
        "model_name": model_name,
        "model_file": model_file,
        "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status": "trained"
    }
    with open(os.path.join(model_folder, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    return model_folder, model_path

# -------------------- TRAIN MODEL --------------------
def train_model(csv_path: str, target_col: str, model_type: str, model_name: str, exclude_cols=None):
    model_folder = os.path.join(MODELS_DIR, model_name)
    if os.path.exists(model_folder):
        raise ValueError(f"Model with name '{model_name}' already exists. Please use a different name or delete the existing one.")
    df = pd.read_csv(csv_path)
    train_save_path = os.path.join(DATA_DIR, os.path.basename(csv_path))
    df.to_csv(train_save_path, index=False)

    if exclude_cols:
        df = df.drop(columns=exclude_cols, errors="ignore")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Buat folder model sekali saja
    if os.path.exists(model_folder):
        raise ValueError(f"Model with name '{model_name}' already exists.")
    os.makedirs(model_folder, exist_ok=True)

    # Binary Encoding untuk fitur kategorikal
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    encoder = None
    if cat_cols:
        encoder = BinaryEncoder(cols=cat_cols)
        X = encoder.fit_transform(X)

        # Simpan encoder + feature names
        joblib.dump(encoder, os.path.join(model_folder, "encoder.pkl"))
        with open(os.path.join(model_folder, "feature_names.json"), "w") as f:
            json.dump(encoder.get_feature_names_out().tolist(), f)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    mlflow.autolog()

    model_ext = "pkl"
    if model_type == "logreg":
        model = LogisticRegression(max_iter=1000)
    elif model_type == "svc":
        model = SVC(probability=True)
    elif model_type == "dt":
        param_dist = {"max_depth": randint(2, 10), "min_samples_split": randint(2, 10)}
        model = RandomizedSearchCV(DecisionTreeClassifier(), param_distributions=param_dist, n_iter=10, cv=3)
    elif model_type == "rf":
        param_dist = {"n_estimators": randint(50, 150), "max_depth": randint(3, 10)}
        model = RandomizedSearchCV(RandomForestClassifier(), param_distributions=param_dist, n_iter=10, cv=3)
    elif model_type == "ann":
        base_model = keras.Sequential([
            keras.layers.Input(shape=(X_train.shape[1],)),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(1, activation="sigmoid")
        ])
        model = tfmot.sparsity.keras.prune_low_magnitude(
            base_model,
            pruning_schedule=tfmot.sparsity.keras.PolynomialDecay(
                initial_sparsity=0.0,
                final_sparsity=0.5,
                begin_step=0,
                end_step=len(X_train) // 32 * 10
            )
        )
        model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
        model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=10, verbose=0)
        model_ext = "tflite"
    else:
        raise ValueError("Unsupported model type")

    if model_type != "ann":
        model.fit(X_train, y_train)

    # Simpan model + metadata
    model_folder, model_path = save_model_with_metadata(model, model_name, model_type, model_ext)

    # Validasi
    if model_type != "ann":
        preds = model.predict(X_val)
    else:
        preds = (model.predict(X_val) > 0.5).astype(int).ravel()

    report = classification_report(y_val, preds, output_dict=True)
    accuracy_val = report.pop("accuracy", None)

    return {
        "model_name": model_name,
        "model_folder": os.path.basename(model_folder),
        "model_file": os.path.basename(model_path),
        "metrics": {"accuracy": accuracy_val, "f1": f1_score(y_val, preds)},
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_val, preds).tolist()
    }
