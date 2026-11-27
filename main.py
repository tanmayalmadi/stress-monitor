import os
import sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR.parent.parent / "model"
FRONTEND_DIR = BASE_DIR.parent / "frontend"
DATA_FILE = MODEL_DIR / "heldout_test_window_predictions.csv"

sys.path.insert(0, str(MODEL_DIR))
from predict_relative_stress import GRURegressor, MLPRegressor

MODEL_PATH = Path(os.environ.get("MODEL_PATH", MODEL_DIR / "relative_stress_regression_reduced.pt"))
if not MODEL_PATH.exists():
    raise SystemExit(f"Checkpoint not found: {MODEL_PATH}. Run model/train.py first.")

CKPT = torch.load(MODEL_PATH, map_location="cpu", weights_only=False)
FEATURES = CKPT["feature_cols"]
MEDIANS = pd.Series(CKPT["medians"]).reindex(FEATURES).fillna(0.0)
MEANS = pd.Series(CKPT["feature_means"]).reindex(FEATURES).fillna(0.0)
STDS = pd.Series(CKPT["feature_stds"]).reindex(FEATURES).replace(0, 1.0).fillna(1.0)
TARGET_MEAN = float(CKPT["target_mean"])
TARGET_STD = float(CKPT["target_std"])
MIN_OBS = 10

MEMBERS = []
for m in CKPT["members"]:
    net = MLPRegressor(len(FEATURES)) if m["architecture"] == "MLP" else GRURegressor(len(FEATURES))
    net.load_state_dict(m["state_dict"])
    net.eval()
    MEMBERS.append((int(m["window_minutes"]), net))

LIVE = deque(maxlen=240)

app = FastAPI(title="StressSense API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_origin_regex=r"^chrome-extension://.*$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


class Observation(BaseModel):
    timestamp: str | None = None
    features: dict[str, float | None]


class PredictRequest(BaseModel):
    observations: list[Observation]


def run_ensemble(observations):
    frame = pd.DataFrame([o.features for o in observations]).reindex(columns=FEATURES)
    frame = frame.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    supplied = [c for c in FEATURES if frame[c].notna().any()]
    frame = frame.fillna(MEDIANS).fillna(0.0)
    X = ((frame - MEANS) / STDS).fillna(0.0).to_numpy(dtype=np.float32)
    preds = []
    with torch.inference_mode():
        for window, net in MEMBERS:
            sample = torch.from_numpy(X[-window:][None, :, :])
            preds.append(float(net(sample).item()))
    return float(np.mean(preds)) * TARGET_STD + TARGET_MEAN, supplied


@app.get("/api/health")
def health():
    return {
        "status": "connected",
        "application": "StressSense",
        "features": len(FEATURES),
        "members": len(MEMBERS),
        "min_observations": MIN_OBS,
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    if len(req.observations) < MIN_OBS:
        raise HTTPException(422, f"Need at least {MIN_OBS} one-minute observations")
    value, supplied = run_ensemble(req.observations)
    stamp = req.observations[-1].timestamp or datetime.now(timezone.utc).isoformat()
    result = {
        "timestamp": stamp,
        "predicted_relative_stress": value,
        "scale": TARGET_STD,
        "features_supplied": len(supplied),
        "features_imputed": len(FEATURES) - len(supplied),
    }
    LIVE.append(result)
    return result


@app.get("/api/live")
def live():
    return {"predictions": list(LIVE)}


def load_demo_frame():
    if not DATA_FILE.exists():
        raise HTTPException(404, "Prediction CSV not found. Run model/make_demo_csv.py")
    df = pd.read_csv(DATA_FILE)
    required = {"PP", "block_id", "timestamp", "predicted_relative_stress", "actual_Stress_diff"}
    if not required.issubset(df.columns):
        raise HTTPException(400, "Incorrect CSV format")
    if df.empty:
        raise HTTPException(404, "No predictions available")
    return df


@app.get("/api/blocks")
def get_blocks():
    df = load_demo_frame()
    return {"blocks": df[["PP", "block_id"]].drop_duplicates().to_dict(orient="records")}


@app.get("/api/demo")
def demo(block_id: str | None = None):
    df = load_demo_frame()
    if block_id is None:
        block_id = str(df["block_id"].iloc[0])
    selected = df[df["block_id"].astype(str) == block_id].sort_values("timestamp")
    if selected.empty:
        raise HTTPException(404, "Block not found")
    return {
        "mode": "historical_test_predictions",
        "block_id": block_id,
        "participant": str(selected["PP"].iloc[0]),
        "scale": TARGET_STD,
        "predictions": [
            {
                "timestamp": str(r["timestamp"]),
                "predicted_relative_stress": float(r["predicted_relative_stress"]),
                "actual_stress_diff": float(r["actual_Stress_diff"]),
            }
            for _, r in selected.iterrows()
        ],
    }


app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
