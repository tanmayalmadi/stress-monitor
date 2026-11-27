#!/usr/bin/env python3
"""
Train the reduced-feature Relative Stress Regression ensemble.

Preserves the documented model family:
  - MLP and GRU
  - 5- and 10-observation windows
  - seeds 0 and 1 (8 members total)
  - participant-level 15/5/5 split from the original checkpoint
  - weighted MSE with equal total weight per block
  - preprocessing fitted on training participants only

The original training script was not available. Optimizer/training defaults below
are explicit reconstruction choices, not claims about the original run.
"""

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


REMOVED_FEATURES = {
    "Squality", "Sneutral", "Shappy", "Ssad", "Sangry",
    "Ssurprised", "Sscared", "Sdisgusted", "Svalence",
}
REQUIRED_COLUMNS = {"PP", "block_id", "timestamp", "Stress_diff"}
TARGET = "Stress_diff"


class MLPRegressor(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim * 2, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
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
            nn.Linear(64, 48),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(48, 1),
        )

    def forward(self, x):
        _, h = self.gru(x)
        return self.head(h[-1]).squeeze(1)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_split_from_original_checkpoint(path):
    """Reuse the exact participant split recorded in the original .pt file."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    needed = ("train_people", "validation_people", "test_people")
    if not all(k in checkpoint for k in needed):
        raise ValueError("Original checkpoint does not contain the participant split.")
    return checkpoint


def get_feature_columns(df, original_feature_cols=None):
    # Use the exact original predictor list, minus only the nine requested columns.
    if original_feature_cols:
        cols = [c for c in original_feature_cols if c not in REMOVED_FEATURES]
    else:
        excluded = REQUIRED_COLUMNS | {
            "PP", "Blok", "Condition", "timestamp", "Stress",
            "Stress_avg_person", "Stress_diff", "minute_in_block",
            "block_minutes",
        }
        cols = [
            c for c in df.columns
            if c not in excluded and c not in REMOVED_FEATURES
            and pd.api.types.is_numeric_dtype(df[c])
        ]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Training CSV is missing predictor columns: {missing}")
    if len(cols) != 50:
        raise ValueError(
            f"Expected 50 predictors after removing the nine emotion columns; found {len(cols)}. "
            f"Selected columns: {cols}"
        )
    return cols


def prepare_data(df, feature_cols, train_people):
    # Convert timestamps and sort observations in chronological block order.
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["PP", "block_id", "timestamp", TARGET])
    df["PP"] = df["PP"].astype(str)
    df["block_id"] = df["block_id"].astype(str)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])
    df = df.sort_values(["PP", "block_id", "timestamp"]).reset_index(drop=True)

    train_rows = df[df["PP"].isin(train_people)]
    if train_rows.empty:
        raise ValueError("No rows found for training participants.")

    # Fit imputation/scaling using training participants only.
    train_features = train_rows[feature_cols].apply(pd.to_numeric, errors="coerce")
    medians = train_features.median().fillna(0.0)
    train_imputed = train_features.fillna(medians).replace([np.inf, -np.inf], np.nan)
    train_imputed = train_imputed.fillna(medians)
    feature_means = train_imputed.mean()
    feature_stds = train_imputed.std(ddof=0).replace(0, 1.0).fillna(1.0)

    # Target normalization uses one target per training block, not repeated minute rows.
    train_block_targets = (
        train_rows.groupby(["PP", "block_id"], as_index=False)[TARGET].first()[TARGET]
        .astype(float)
    )
    target_mean = float(train_block_targets.mean())
    target_std = float(train_block_targets.std(ddof=0))
    if not np.isfinite(target_std) or target_std == 0:
        target_std = 1.0

    # Apply the training-only transforms to all participants.
    all_features = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    all_features = all_features.replace([np.inf, -np.inf], np.nan)
    all_features = all_features.fillna(medians).fillna(0.0)
    X = ((all_features - feature_means) / feature_stds).replace(
        [np.inf, -np.inf], 0.0
    ).fillna(0.0).to_numpy(dtype=np.float32)

    y = ((df[TARGET].to_numpy(dtype=np.float32) - target_mean) / target_std)
    df["_row_index"] = np.arange(len(df))
    return df, X, y, {
        "medians": medians.to_dict(),
        "feature_means": feature_means.to_dict(),
        "feature_stds": feature_stds.to_dict(),
        "target_mean": target_mean,
        "target_std": target_std,
    }


def make_windows(df, X, y, people, window):
    windows, targets, block_keys = [], [], []
    subset = df[df["PP"].isin(people)]
    for (person, block), group in subset.groupby(["PP", "block_id"], sort=False):
        idx = group["_row_index"].to_numpy(dtype=int)
        if len(idx) < window:
            continue
        # One sample per rolling window endpoint, matching the inference procedure.
        for end in range(window - 1, len(idx)):
            sample_idx = idx[end - window + 1:end + 1]
            windows.append(X[sample_idx])
            targets.append(y[idx[end]])
            block_keys.append(f"{person}::{block}")
    if not windows:
        raise ValueError(f"No windows available for window length {window}.")
    return (
        np.asarray(windows, dtype=np.float32),
        np.asarray(targets, dtype=np.float32),
        np.asarray(block_keys, dtype=str),
    )


def block_equal_weights(block_keys):
    _, inverse, counts = np.unique(block_keys, return_inverse=True, return_counts=True)
    # Every block has total sample weight exactly 1 before normalization.
    weights = 1.0 / counts[inverse].astype(np.float32)
    return weights


def block_mae(pred, target, block_keys, target_mean, target_std):
    pred_real = pred * target_std + target_mean
    target_real = target * target_std + target_mean
    frame = pd.DataFrame({
        "block": block_keys,
        "pred": pred_real,
        "target": target_real,
    })
    by_block = frame.groupby("block", as_index=False).agg(
        pred=("pred", "mean"), target=("target", "first")
    )
    return float(np.mean(np.abs(by_block["pred"] - by_block["target"])))


def train_one(architecture, window, seed, train_data, val_data, input_dim,
              target_mean, target_std, epochs, patience, batch_size, learning_rate):
    set_seed(seed)
    model = MLPRegressor(input_dim) if architecture == "MLP" else GRURegressor(input_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    Xtr, ytr, btr = train_data
    Xva, yva, bva = val_data
    wtr = block_equal_weights(btr)
    dataset = TensorDataset(
        torch.from_numpy(Xtr),
        torch.from_numpy(ytr),
        torch.from_numpy(wtr),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    best_mae = float("inf")
    best_state = None
    best_epoch = 0
    stale = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb, wb in loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = (wb * (pred - yb).pow(2)).sum() / wb.sum().clamp_min(1e-8)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(torch.from_numpy(Xva)).cpu().numpy()
        score = block_mae(val_pred, yva, bva, target_mean, target_std)

        if score < best_mae:
            best_mae = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    return model, best_epoch, best_mae


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="relative_stress_regression_package/stress_monitor/model/swell1_blocks.csv")
    parser.add_argument("--original-checkpoint", default="relative_stress_regression_package/stress_monitor/model/relative_stress_regression.pt",
                        help="Used to reuse the original 15/5/5 participant split.")
    parser.add_argument("--output", default="relative_stress_regression_reduced.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    df = pd.read_csv(args.input)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    original = load_split_from_original_checkpoint(args.original_checkpoint)
    train_people = list(map(str, original["train_people"]))
    val_people = list(map(str, original["validation_people"]))
    test_people = list(map(str, original["test_people"]))

    people_in_csv = set(df["PP"].astype(str).unique())
    for label, people in [("train", train_people), ("validation", val_people), ("test", test_people)]:
        absent = set(people) - people_in_csv
        if absent:
            raise ValueError(f"CSV is missing {label} participants: {sorted(absent)}")

    feature_cols = get_feature_columns(df, original.get("feature_cols"))
    print(f"Using {len(feature_cols)} predictors.")
    print("Removed:", ", ".join(sorted(REMOVED_FEATURES)))

    df, X, y, prep = prepare_data(df, feature_cols, train_people)

    member_specs = [
        ("MLP", 5, 0), ("MLP", 5, 1),
        ("GRU", 5, 0), ("GRU", 5, 1),
        ("MLP", 10, 0), ("MLP", 10, 1),
        ("GRU", 10, 0), ("GRU", 10, 1),
    ]

    members, summaries = [], []
    for architecture, window, seed in member_specs:
        print(f"\nTraining {architecture}, window={window}, seed={seed}")
        tr = make_windows(df, X, y, train_people, window)
        va = make_windows(df, X, y, val_people, window)
        te = make_windows(df, X, y, test_people, window)

        model, best_epoch, val_mae = train_one(
            architecture, window, seed, tr, va, len(feature_cols),
            prep["target_mean"], prep["target_std"],
            args.epochs, args.patience, args.batch_size, args.learning_rate,
        )
        model.eval()
        with torch.no_grad():
            test_pred = model(torch.from_numpy(te[0])).cpu().numpy()
        test_mae = block_mae(
            test_pred, te[1], te[2], prep["target_mean"], prep["target_std"]
        )

        members.append({
            "architecture": architecture,
            "window_minutes": window,
            "seed": seed,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        })
        summaries.append({
            "architecture": architecture,
            "window_minutes": window,
            "seed": seed,
            "best_epoch": best_epoch,
            "validation_block_MAE": val_mae,
            "test_block_MAE": test_mae,
        })
        print(f"best epoch={best_epoch}, validation block MAE={val_mae:.4f}, "
              f"test block MAE={test_mae:.4f}")

    # Ensemble held-out test evaluation: average member predictions at each endpoint,
    # then average endpoints within each block before calculating block-level metrics.
    test_windows = {w: make_windows(df, X, y, test_people, w) for w in (5, 10)}
    ensemble_frames = []
    for member in members:
        data = test_windows[member["window_minutes"]]
        model = (MLPRegressor(len(feature_cols)) if member["architecture"] == "MLP"
                 else GRURegressor(len(feature_cols)))
        model.load_state_dict(member["state_dict"])
        model.eval()
        with torch.no_grad():
            pred = model(torch.from_numpy(data[0])).numpy()
        ensemble_frames.append(pd.DataFrame({
            "block": data[2],
            "pred": pred,
            "target": data[1],
        }))
    # Different windows have different endpoint counts. Aggregate each member per block,
    # then average the eight block-level predictions.
    member_block_preds = []
    for frame in ensemble_frames:
        member_block_preds.append(frame.groupby("block")["pred"].mean().rename(
            f"m{len(member_block_preds)}"
        ))
    joined = pd.concat(member_block_preds, axis=1)
    block_pred = joined.mean(axis=1)
    block_target = ensemble_frames[0].groupby("block")["target"].first()
    yhat = block_pred.to_numpy() * prep["target_std"] + prep["target_mean"]
    ytrue = block_target.loc[block_pred.index].to_numpy() * prep["target_std"] + prep["target_mean"]
    mae = float(np.mean(np.abs(yhat - ytrue)))
    rmse = float(np.sqrt(np.mean((yhat - ytrue) ** 2)))
    denom = float(np.sum((ytrue - ytrue.mean()) ** 2))
    r2 = float(1 - np.sum((ytrue - yhat) ** 2) / denom) if denom > 0 else float("nan")

    checkpoint = {
        "model_type": "Relative Stress Regression Ensemble (reduced 50 features)",
        "target": TARGET,
        "target_definition": "Stress_diff = block Stress - participant average block Stress",
        "feature_cols": feature_cols,
        **prep,
        "train_people": train_people,
        "validation_people": val_people,
        "test_people": test_people,
        "members": members,
        "member_summaries": summaries,
        "metrics": {
            "test_block_MAE": mae,
            "test_block_RMSE": rmse,
            "test_block_R2": r2,
        },
        "notes": [
            "Reduced feature set: original 59 predictors minus the nine emotion-classification outputs.",
            "MLP/GRU architecture, 5/10 observation windows, two seeds each.",
            "Participant split reused from the original checkpoint.",
            "Imputation and feature scaling fitted on training participants only.",
            "Weighted MSE gives each block equal total sample weight.",
            "Optimizer/training defaults are reconstructed because the original train.py was unavailable.",
            "Predictions are relative block-level stress differences, not clinical measurements.",
        ],
    }
    torch.save(checkpoint, args.output)
    pd.DataFrame(summaries).to_csv(
        Path(args.output).with_name("reduced_ensemble_results.csv"), index=False
    )
    print("\nSaved:", args.output)
    print("Ensemble held-out block metrics:")
    print(f"MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}")
    print("Saved reduced_ensemble_results.csv")


if __name__ == "__main__":
    main()
