import os
import numpy as np
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


DATA_PATH = "input/sales.csv"
MODEL_PATH = "model.joblib"


def load_data():
    df = pd.read_csv(DATA_PATH)

    if not {"store", "item", "sales"}.issubset(df.columns):
        raise ValueError("CSV must contain: store, item, sales")

    X = df[["store", "item"]]
    y = df["sales"]

    return X, y


def build_pipeline():

    # Ensure OneHotEncoder returns dense arrays to avoid sparse/dense mismatch for LinearRegression
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse=False), ["store", "item"])
        ]
    )

    model = LinearRegression()

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


def train_model():

    X, y = load_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = build_pipeline()

    # =========================
    # GRID SEARCH
    # =========================
    param_grid = {
        "model__fit_intercept": [True, False],
        "model__positive": [False, True]
    }

    grid = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=3,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1
    )

    mlflow.set_experiment("sales_linear_regression_grid")

    with mlflow.start_run():

        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_

        preds = best_model.predict(X_test)

        mae = mean_absolute_error(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))
        r2 = r2_score(y_test, preds)

        # MLflow logs
        mlflow.log_params(grid.best_params_)
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)

        mlflow.sklearn.log_model(best_model, "model")

        # save local model
        joblib.dump(best_model, MODEL_PATH)

    print("✅ Training done")
    print("Best params:", grid.best_params_)

    return best_model, mae, rmse, r2