import numpy as np
import pandas as pd
import joblib
import tensorflow as tf

from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

from utils import regression_metrics


# =========================
# DATASET
# =========================
def build_dataset(values):
    X, y = [], []

    for i in range(13, len(values)):
        window = values[i-13:i]
        diffs = [window[j+1] - window[j] for j in range(12)]
        X.append(diffs)
        y.append(values[i] - values[i-1])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    return X.reshape(-1, 1, 12), y


# =========================
# MODEL
# =========================
def build_model(units, lr):
    model = Sequential([
        LSTM(units, input_shape=(1, 12)),
        Dense(1)
    ])
    model.compile(
        optimizer=tf.keras.optimizers.RMSprop(learning_rate=lr),
        loss="mse"
    )
    return model


df = pd.read_csv("input/sales.csv")

sales = (
    df["sales"].values
    if "sales" in df.columns
    else df.select_dtypes(include="number").iloc[:, 0].values
)

X, y = build_dataset(sales)

# split evaluation set
split = int(len(X) * 0.8)
X_train, X_val = X[:split], X[split:]
y_train, y_val = y[:split], y[split:]


# =========================
# SCALER
# =========================
scaler = StandardScaler()

combined_train = np.concatenate(
    [y_train.reshape(-1, 1), X_train.reshape(X_train.shape[0], 12)],
    axis=1
)

scaler.fit(combined_train)

def scale(X, y):
    combined = np.concatenate([y.reshape(-1, 1), X.reshape(X.shape[0], 12)], axis=1)
    scaled = scaler.transform(combined)
    return scaled[:, 1:].reshape(-1, 1, 12), scaled[:, 0]


X_train_s, y_train_s = scale(X_train, y_train)
X_val_s, y_val_s = scale(X_val, y_val)


# =========================
# GRID SEARCH
# =========================
units_list = [16, 32, 64]
lr_list = [0.001, 0.0005]
batch_list = [16, 32]

best_loss = float("inf")
best_model = None


for u in units_list:
    for lr in lr_list:
        for batch in batch_list:

            model = build_model(u, lr)

            model.fit(
                X_train_s,
                y_train_s,
                epochs=15,
                batch_size=batch,
                validation_split=0.1,
                verbose=0
            )

            pred = model.predict(X_val_s, verbose=0).flatten()

            mae, rmse, mape, r2 = regression_metrics(y_val_s, pred)

            print(f"units={u} lr={lr} batch={batch}")
            print(f"MAE={mae:.4f} RMSE={rmse:.4f} R2={r2:.4f}")

            if rmse < best_loss:
                best_loss = rmse
                best_model = model

                best_metrics = (mae, rmse, mape, r2)


# =========================
# SAVE MODEL
# =========================
best_model.save("lstm_sales_prediction_model.keras")
joblib.dump(scaler, "scaler.joblib")

mae, rmse, mape, r2 = best_metrics

# =========================
# EXPORT METRICS FOR PROMETHEUS
# =========================
with open("model_metrics.prom", "w") as f:
    f.write(f"model_mae {mae}\n")
    f.write(f"model_rmse {rmse}\n")
    f.write(f"model_mape {mape}\n")
    f.write(f"model_r2 {r2}\n")

print("TRAINING DONE + METRICS SAVED")