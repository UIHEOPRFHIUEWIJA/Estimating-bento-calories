"""Shared, ID-aligned validation metrics for nutrition predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd


NUTRIENTS = (
    ("calories", "kcal", 0),
    ("fat_g", "g", 2),
    ("carb_g", "g", 3),
    ("protein_g", "g", 4),
)
PREDICTION_COLUMNS = tuple(f"pred_{name}" for name, _, _ in NUTRIENTS)


def _checked_folds(values: pd.Series, source: str) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    array = numeric.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(array).all() or (array < 0).any() or (array % 1 != 0).any():
        raise ValueError(f"{source}: validation_fold must contain nonnegative integers")
    return numeric.astype(np.int64)


def evaluate_validation(predictions: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    """Align IDs and folds to trusted cohort truth, then score each nutrient."""
    required = {"dish_id", "validation_fold", "model", *PREDICTION_COLUMNS}
    if missing := required - set(predictions.columns):
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    truth_required = {"dish_id", "validation_fold", *(name for name, _, _ in NUTRIENTS)}
    if missing := truth_required - set(truth.columns):
        raise ValueError(f"Missing truth columns: {sorted(missing)}")
    if predictions.empty or truth.empty:
        raise ValueError("Validation predictions and truth must not be empty")
    if predictions.duplicated(["model", "dish_id"]).any():
        raise ValueError("Duplicate model/dish_id predictions")
    if truth["dish_id"].duplicated().any():
        raise ValueError("Duplicate truth dish_id")
    predictions = predictions.copy()
    truth = truth.copy()
    predictions["validation_fold"] = _checked_folds(
        predictions["validation_fold"], "Predictions"
    )
    truth["validation_fold"] = _checked_folds(truth["validation_fold"], "Truth")

    expected = set(truth["dish_id"])
    rows = []
    for model, frame in predictions.groupby("model", sort=True):
        if set(frame["dish_id"]) != expected or len(frame) != len(expected):
            raise ValueError(f"{model}: predictions do not exactly match the validation cohort")
        aligned = truth.merge(
            frame, on="dish_id", how="left", validate="one_to_one", sort=False,
            suffixes=("_truth", "_pred"),
        )
        mismatched = aligned["validation_fold_truth"] != aligned["validation_fold_pred"]
        if mismatched.any():
            ids = aligned.loc[mismatched, "dish_id"].tolist()
            raise ValueError(f"{model}: validation fold mismatch for dish IDs {ids}")
        for name, unit, _ in NUTRIENTS:
            y = aligned[name].to_numpy(dtype=float)
            pred = aligned[f"pred_{name}"].to_numpy(dtype=float)
            if not np.isfinite(pred).all():
                raise ValueError(f"{model}: nonfinite {name} predictions")
            errors = pred - y
            rows.append({
                "model": model, "target": name, "unit": unit,
                "n_dishes": len(y),
                "mae": float(np.mean(np.abs(errors))),
                "rmse": float(np.sqrt(np.mean(errors ** 2))),
                "median_absolute_error": float(np.median(np.abs(errors))),
                "p90_absolute_error": float(np.quantile(np.abs(errors), 0.9)),
            })
    return pd.DataFrame(rows)
