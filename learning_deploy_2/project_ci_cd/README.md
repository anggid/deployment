This project contains a full pipeline for:

* LSTM sales forecasting
* Data drift monitoring 

# ⚙️ How to Run (Local Setup)

## 1. Open project folder

```bash
cd {nama project}
```

---

## 2. Create virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
```

---

## 3. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 4. Prepare input data (for project that need input data for training)

Place your dataset here:

```bash
input/sales.csv
```

Format:

* Must contain column `sales`
* OR first numeric column will be used automatically

---

## 5. Run the system (MAIN APP)

```bash
python app.py
```

---

# System Behavior

Once running, the system will:

## 1. API predictions

* LSTM model serves predictions via FastAPI

## 2. Compute metrics

Metrics are exposed to Prometheus, for instance:

* `psi_score`
* `kl_divergence`

---

## 3. Auto retraining trigger for get metrics monitor

If:

```text
PSI > threshold OR KL > threshold
```


---
## The services have automated setups. However, these are the way for manual setups.

# Prometheus Setup

Run Prometheus:

```bash
prometheus --config.file=prometheus.yml
```

# Grafana Dashboard

Connect Grafana to Prometheus and visualize:

### 🔹 Data Drift

* `psi_score`
* `kl_divergence`

### 🔹 Model Performance

* `model_mae`
* `model_rmse`
* `model_mape`
* `model_r2`

### 🔹 System Metrics

* `api_requests_total`
* `prediction_total`
* `prediction_latency_seconds`

---
## for services that auto-retraining model:
# Auto Retraining Flow

```text
API Request
   ↓
Prediction (LSTM)
   ↓
Compute PSI + KL
   ↓
Check Threshold
   ↓
If drift detected:
    → run train.py
    → grid search LSTM
    → save best model
    → reload model
```

