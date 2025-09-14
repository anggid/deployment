from fastapi import FastAPI, UploadFile, HTTPException, UploadFile, Form
import os, shutil, tempfile, pandas as pd, json, glob, numpy as np
from schemas import TrainRequest, TrainResponse, PredictRequest, PredictResponse, DeployRequest, DeployResponse
from train_service import train_model, MODELS_DIR
from predict_service import predict
from drift_utils import kl_divergence, psi
from typing import Dict, List, Optional


app = FastAPI(title="Classification API", version="4.0")
DATA_PRED_DIR = "data/predict"
os.makedirs(DATA_PRED_DIR, exist_ok=True)

@app.post("/train", response_model=TrainResponse)
async def train_endpoint(
    file: UploadFile,
    model_name: str = Form(..., example="rf_model_v1"),
    target_col: str = Form(..., example="target"),
    model_type: str = Form(..., example="rf"),
    exclude_cols: Optional[str] = Form(None, example="id,date")
):
    tmp_dir = tempfile.mkdtemp()
    tmp_path = os.path.join(tmp_dir, file.filename)

    with open(tmp_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    exclude_list = exclude_cols.split(",") if exclude_cols else None

    result = train_model(
        tmp_path,
        target_col,
        model_type,
        model_name,
        exclude_list
    )

    shutil.rmtree(tmp_dir)
    return result


@app.post("/deploy", response_model=DeployResponse)
async def deploy_model_endpoint(req: DeployRequest):
    folders = [f for f in os.listdir(MODELS_DIR) if f.startswith(req.model_name)]
    if not folders:
        raise HTTPException(status_code=404, detail="Model not found")
    folder_path = os.path.join(MODELS_DIR, folders[-1])
    meta_file = os.path.join(folder_path, "metadata.json")

    # baca metadata
    with open(meta_file, "r") as f:
        meta = json.load(f)

    # kalau list → ambil entri terakhir
    if isinstance(meta, list):
        meta = meta[-1]

    # reset semua model lain ke trained
    for f in os.listdir(MODELS_DIR):
        meta_f = os.path.join(MODELS_DIR, f, "metadata.json")
        if os.path.exists(meta_f):
            with open(meta_f, "r") as m:
                mdata = json.load(m)

            if isinstance(mdata, list):
                # update hanya entri terakhir
                if mdata[-1]["status"] == "deployed":
                    mdata[-1]["status"] = "trained"
            else:
                if mdata["status"] == "deployed":
                    mdata["status"] = "trained"

            with open(meta_f, "w") as mw:
                json.dump(mdata, mw, indent=2)

    # set model ini ke deployed
    meta["status"] = "deployed"

    # tulis balik (kalau list, update last entry; kalau dict, langsung overwrite)
    with open(meta_file, "r") as f:
        current_meta = json.load(f)

    if isinstance(current_meta, list):
        current_meta[-1] = meta
        new_meta = current_meta
    else:
        new_meta = meta

    with open(meta_file, "w") as f:
        json.dump(new_meta, f, indent=2)

    return {
        "model_name": meta["model_name"],
        "model_folder": folders[-1],
        "model_file": meta["model_file"],
        "status": "deployed"
    }

@app.post("/undeploy", response_model=DeployResponse)
async def undeploy_model_endpoint(req: DeployRequest):
    folders = [f for f in os.listdir(MODELS_DIR) if f.startswith(req.model_name)]
    if not folders:
        raise HTTPException(status_code=404, detail="Model not found")

    folder_path = os.path.join(MODELS_DIR, folders[-1])
    meta_file = os.path.join(folder_path, "metadata.json")

    # baca metadata
    with open(meta_file, "r") as f:
        meta = json.load(f)

    # kalau list → ambil entri terakhir
    if isinstance(meta, list):
        meta = meta[-1]

    # ubah status ke trained
    meta["status"] = "trained"

    # tulis balik (kalau list → update entri terakhir, kalau dict → langsung overwrite)
    with open(meta_file, "r") as f:
        current_meta = json.load(f)

    if isinstance(current_meta, list):
        current_meta[-1] = meta
        new_meta = current_meta
    else:
        new_meta = meta

    with open(meta_file, "w") as f:
        json.dump(new_meta, f, indent=2)

    return {
        "model_name": meta["model_name"],
        "model_folder": folders[-1],
        "model_file": meta["model_file"],
        "status": "undeployed"
    }

@app.post("/predict", response_model=PredictResponse)
async def predict_endpoint(request: PredictRequest):
    deployed_model = None
    for f in os.listdir(MODELS_DIR):
        meta_file = os.path.join(MODELS_DIR, f, "metadata.json")
        if os.path.exists(meta_file):
            with open(meta_file, "r") as m:
                meta = json.load(m)

            # kalau list → ambil entri terakhir
            if isinstance(meta, list):
                meta = meta[-1]

            if meta.get("status") == "deployed":
                deployed_model = meta
                break

    if not deployed_model:
        raise HTTPException(status_code=400, detail="No model deployed")

    # langsung panggil predict
    return predict(request.features)

@app.post("/monitor_global")
async def monitor_global_endpoint():
    # Ambil file train terakhir
    train_files = sorted(glob.glob("data/train/*.csv"))
    if not train_files:
        return {"kl_divergence": {}, "psi": None}
    df_train = pd.read_csv(train_files[-1])

    # Ambil file test terakhir
    test_files = sorted(glob.glob("data/test/*.csv"))
    if not test_files:
        return {"kl_divergence": {}, "psi": None}
    df_pred = pd.read_csv(test_files[-1])

    kl_results = {}
    for col in df_train.columns:
        if col == "target" or col not in df_pred.columns:
            continue
        train_vals = df_train[col]
        pred_vals = df_pred[col]

        if np.issubdtype(train_vals.dtype, np.number):
            hist_train, _ = np.histogram(train_vals, bins=10)
            hist_pred, _ = np.histogram(pred_vals, bins=10)
            kl_results[col] = kl_divergence(hist_pred, hist_train)
        else:
            freq_train = train_vals.value_counts(normalize=True).to_dict()
            freq_pred = pred_vals.value_counts(normalize=True).to_dict()
            keys = set(freq_train.keys()) | set(freq_pred.keys())
            p = [freq_train.get(k, 0) for k in keys]
            q = [freq_pred.get(k, 0) for k in keys]
            kl_results[col] = kl_divergence(q, p)

    try:
        psi_val = psi(df_train["target"].values, df_pred["target"].values)
    except Exception:
        psi_val = None

    return {"kl_divergence": kl_results, "psi": psi_val}

