import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
CKPT = HERE / "relative_stress_regression_reduced.pt"
SOURCE = HERE / "swell1_blocks.csv"
OUT = HERE / "heldout_test_window_predictions.csv"

ckpt = torch.load(CKPT, map_location="cpu", weights_only=False)
test_people = set(map(str, ckpt["test_people"]))

df = pd.read_csv(SOURCE)
df["PP"] = df["PP"].astype(str)
df = df[df["PP"].isin(test_people)]
df["timestamp"] = pd.to_datetime(df["timestamp"])
df["block_id"] = df["block_id"].astype(str)

with tempfile.TemporaryDirectory() as tmp:
    inp = Path(tmp) / "in.csv"
    out = Path(tmp) / "out.csv"
    df.to_csv(inp, index=False)
    subprocess.run(
        [sys.executable, str(HERE / "predict_relative_stress.py"),
         "--input", str(inp), "--model", str(CKPT), "--output", str(out)],
        check=True,
    )
    pred = pd.read_csv(out)

truth = df[["PP", "block_id", "timestamp", "Stress_diff"]].copy()
truth["timestamp"] = truth["timestamp"].astype(str)
pred["timestamp"] = pred["timestamp"].astype(str)
pred["PP"] = pred["PP"].astype(str)
pred["block_id"] = pred["block_id"].astype(str)

merged = pred.merge(truth, on=["PP", "block_id", "timestamp"], how="left")
merged = merged.rename(columns={"Stress_diff": "actual_Stress_diff"})
merged.to_csv(OUT, index=False)
print(f"Saved {len(merged)} rows to {OUT}")
