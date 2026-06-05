import numpy as np
from scipy.stats import entropy


def compute_psi(expected, actual, buckets=50):
    minv = min(expected.min(), actual.min())
    maxv = max(expected.max(), actual.max())

    if minv == maxv:
        return 0.0

    bins = np.linspace(minv, maxv, buckets + 1)

    exp = np.histogram(expected, bins=bins)[0].astype(float)
    act = np.histogram(actual, bins=bins)[0].astype(float)

    exp = exp / (exp.sum() + 1e-12)
    act = act / (act.sum() + 1e-12)

    exp = np.where(exp == 0, 1e-8, exp)
    act = np.where(act == 0, 1e-8, act)

    return float(np.sum((exp - act) * np.log(exp / act)))


def compute_kl(expected, actual, buckets=50):
    minv = min(expected.min(), actual.min())
    maxv = max(expected.max(), actual.max())

    if minv == maxv:
        return 0.0

    bins = np.linspace(minv, maxv, buckets + 1)

    exp = np.histogram(expected, bins=bins)[0].astype(float)
    act = np.histogram(actual, bins=bins)[0].astype(float)

    exp = exp / (exp.sum() + 1e-12)
    act = act / (act.sum() + 1e-12)

    exp = np.where(exp == 0, 1e-8, exp)
    act = np.where(act == 0, 1e-8, act)

    return float(entropy(exp, act))


# =========================
# EVALUATION METRICS
# =========================
def regression_metrics(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    mae = np.mean(np.abs(y_true - y_pred))
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1 - (ss_res / (ss_tot + 1e-8))

    return float(mae), float(rmse), float(mape), float(r2)