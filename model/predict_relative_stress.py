#!/usr/bin/env python3
"""Inference for the reduced 50-feature Relative Stress Regression ensemble."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


class MLPRegressor(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim * 2, 128), nn.ReLU(), nn.Dropout(0.25),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(0.20),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        mu = x.mean(dim=1)
        sd = x.std(dim=1, unbiased=False)
        return self.net(torch.cat([mu, sd], dim=1)).squeeze(1)


class GRURegressor(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.gru = nn.GRU(input_dim, 64, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(64, 48), nn.ReLU(), nn.Dropout(0.20),
            nn.Linear(48, 1),
        )

    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1]).squeeze(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="CSV with features, PP, block_id, timestamp")
    parser.add_argument("--model", default="relative_stress_regression_reduced.pt")
    parser.add_argument("--output", default="predictions.csv")
    args = parser.parse_args()

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    ckpt = torch.load(args.model, map_location="cpu", weights_only=False)
    features = ckpt["feature_cols"]

    df = pd.read_csv(args.input)
    required = {"PP", "block_id", "timestamp"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {sorted(missing)}")
    missing_features = [c for c in features if c not in df.columns]
    if missing_features:
        raise ValueError(
            "Input CSV is missing model features: " + ", ".join(missing_features)
        )

    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["PP", "block_id", "timestamp"])
    df["PP"] = df["PP"].astype(str)
    df["block_id"] = df["block_id"].astype(str)
    df = df.sort_values(["PP", "block_id", "timestamp"]).reset_index(drop=True)

    values = df[features].apply(pd.to_numeric, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan)
    medians = pd.Series(ckpt["medians"]).reindex(features).fillna(0.0)
    means = pd.Series(ckpt["feature_means"]).reindex(features).fillna(0.0)
    stds = pd.Series(ckpt["feature_stds"]).reindex(features).replace(0, 1.0).fillna(1.0)
    values = values.fillna(medians).fillna(0.0)
    X = ((values - means) / stds).replace([np.inf, -np.inf], 0.0).fillna(0.0).to_numpy(
        dtype=np.float32
    )

    input_dim = len(features)
    loaded_members = []
    for member in ckpt["members"]:
        arch = member["architecture"]
        model = MLPRegressor(input_dim) if arch == "MLP" else GRURegressor(input_dim)
        model.load_state_dict(member["state_dict"])
        model.eval()
        loaded_members.append((member["window_minutes"], model))

    outputs = []
    # Group independently by participant and block; no window crosses a block boundary.
    for (person, block), group in df.groupby(["PP", "block_id"], sort=False):
        row_idx = group.index.to_numpy()
        # Preserve the original ensemble convention: emit predictions only after
        # 10 observations, so all 5- and 10-observation members can contribute.
        for end_pos in range(9, len(row_idx)):
            member_preds = []
            for window, model in loaded_members:
                start_pos = end_pos - window + 1
                sample = X[row_idx[start_pos:end_pos + 1]]
                tensor = torch.from_numpy(sample[None, :, :])
                with torch.no_grad():
                    pred_norm = float(model(tensor).item())
                pred = pred_norm * float(ckpt["target_std"]) + float(ckpt["target_mean"])
                member_preds.append(pred)
            outputs.append({
                "PP": person,
                "block_id": block,
                "timestamp": str(df.loc[row_idx[end_pos], "timestamp"]),
                "predicted_relative_stress": float(np.mean(member_preds)),
            })

    if not outputs:
        raise ValueError("No predictions generated. Each block needs at least 10 observations.")

    result = pd.DataFrame(outputs)
    result.to_csv(args.output, index=False)
    print(f"Saved {len(result)} predictions to {args.output}")


if __name__ == "__main__":
    main()
