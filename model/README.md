# Reduced Relative Stress Regression

This package retrains the existing MLP/GRU ensemble after removing only these
nine emotion-classification inputs:

- `Squality`, `Sneutral`, `Shappy`, `Ssad`, `Sangry`
- `Ssurprised`, `Sscared`, `Sdisgusted`, `Svalence`

It retains facial measurements/action units, mouse activity, keyboard activity,
and keyboard ratios. This should leave 50 predictor columns.

## Files

- `train.py`: trains the eight-member ensemble.
- `predict_relative_stress.py`: runs inference with the new checkpoint.
- `requirements.txt`: Python dependencies.

## Important note about reconstruction

The original training script was not available. The code preserves the documented
MLP/GRU architectures, 5/10-observation windows, two seeds per architecture/window,
the participant split stored in the original checkpoint, training-only preprocessing,
and block-equal weighted MSE.

The README/checkpoint did not preserve every optimizer/training hyperparameter.
This reconstruction therefore uses Adam (learning rate 0.001), batch size 128,
up to 100 epochs, and early stopping with patience 15. These are explicit
reconstruction choices and may produce different results from the original model.

## 1. Install

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

## 2. Put the files together

Place these files in one folder:

```text
train.py
predict_relative_stress.py
requirements.txt
swell1_blocks.csv
relative_stress_regression.pt
```

The last file is the original checkpoint. It is used only to reuse the exact
15/5/5 participant split.

## 3. Train the reduced model

```bash
python train.py \
  --input swell1_blocks.csv \
  --original-checkpoint relative_stress_regression.pt \
  --output relative_stress_regression_reduced.pt
```

The script also creates `reduced_ensemble_results.csv`.

## 4. Run inference

The new input CSV must contain the 50 model feature columns plus:

- `PP`
- `block_id`
- `timestamp`

It does not need `Stress`, `Stress_avg_person`, or `Stress_diff`.

```bash
python predict_relative_stress.py \
  --input new_employee_data.csv \
  --model relative_stress_regression_reduced.pt \
  --output predictions.csv
```

Each block needs at least 10 observations to produce ensemble predictions.
No rolling window crosses a participant or block boundary.

## Interpretation and limitations

`Stress_diff = block Stress - participant average block Stress`.

Positive predictions mean above the participant's average; negative predictions
mean below it. This is a relative research-model output, not a clinical stress
measurement or diagnosis.

The existing held-out result was weak (negative R-squared). Retrain and evaluate
on the same held-out participants; do not assume feature removal improves accuracy.
Overlapping rolling windows are not independent labels because `Stress_diff` is
constant within each block.
