"""Group-aware out-of-fold baselines for team member A."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .evaluation import NUTRIENTS, evaluate_validation
from .project_paths import ProjectPaths, sha256_file, write_json


DEFAULT_ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0)


def load_cohort_and_training_features(paths: ProjectPaths, cohort_path: Path):
    cohort = pd.read_csv(cohort_path, dtype={"dish_id": str, "split": str,
                                              "group_id": str, "validation_fold": "Int64"})
    if cohort["dish_id"].duplicated().any():
        raise ValueError("Cohort contains duplicate dish IDs")
    train = cohort.loc[cohort["split"] == "train"].copy()
    if len(train) != 2753 or set(train["validation_fold"].dropna().astype(int)) != set(range(5)):
        raise ValueError("Unexpected frozen five-fold training cohort")
    if train["validation_fold"].isna().any():
        raise ValueError("Training row has no validation fold")
    if cohort.loc[cohort["split"] == "test", "validation_fold"].notna().any():
        raise ValueError("Test row must not have a validation fold")
    if train.groupby("group_id")["validation_fold"].nunique().max() != 1:
        raise ValueError("A group was split across validation folds")

    source = paths.features / "train_resnet18.npz"
    with np.load(source, allow_pickle=False) as data:
        source_ids = data["dish_ids"].astype(str)
        all_features = data["features"]
        all_targets = data["targets"]
        names = tuple(data["target_names"].astype(str))
    if names != ("calories", "mass_g", "fat_g", "carb_g", "protein_g"):
        raise ValueError(f"Unexpected target order: {names}")
    if len(source_ids) != len(set(source_ids)) or all_features.shape != (len(source_ids), 512):
        raise ValueError("Invalid feature array or duplicate IDs")
    if set(train["dish_id"]) - set(source_ids):
        raise ValueError("Final cohort has IDs absent from feature array")
    # Current snapshots already exclude this dish; the legacy snapshot contains it.
    # Accept either version, but reject any other unexplained extra rows.
    extra_ids = set(source_ids) - set(train["dish_id"])
    unexpected_ids = extra_ids - {"dish_1560974769"}
    if unexpected_ids:
        raise ValueError(f"Unexpected feature/cohort difference: {sorted(unexpected_ids)}")
    index = {dish_id: i for i, dish_id in enumerate(source_ids)}
    selected = np.asarray([index[dish_id] for dish_id in train["dish_id"]])
    x = all_features[selected].astype(np.float64)
    y = all_targets[selected].astype(np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite features or targets")
    if (y[:, 1] <= 0).any():
        raise ValueError("Nonpositive mass in final cohort")
    return train, x, y, source


def _fit_predict(kind: str, x_train, y_train, x_val, alpha: float):
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    if kind == "direct":
        model.fit(x_train, y_train[:, [0, 2, 3, 4]])
        return np.maximum(model.predict(x_val), 0.0)
    if kind == "density_mass":
        mass = y_train[:, 1]
        densities = y_train[:, [0, 2, 3, 4]] / mass[:, None]
        model.fit(x_train, np.column_stack((mass, densities)))
        intermediate = np.maximum(model.predict(x_val), 0.0)
        return intermediate[:, [0]] * intermediate[:, 1:]
    raise ValueError(f"Unknown model: {kind}")


def _choose_alpha(kind, x, y, groups, alphas):
    inner = GroupKFold(n_splits=4)
    scores = []
    for alpha in alphas:
        fold_scores = []
        for fit_index, val_index in inner.split(x, groups=groups):
            pred = _fit_predict(kind, x[fit_index], y[fit_index], x[val_index], alpha)
            scale = np.std(y[fit_index][:, [0, 2, 3, 4]], axis=0)
            scale = np.where(scale > 0, scale, 1.0)
            absolute_error = np.abs(pred - y[val_index][:, [0, 2, 3, 4]])
            fold_scores.append(float(np.mean(np.mean(absolute_error, axis=0) / scale)))
        scores.append(float(np.mean(fold_scores)))
    winner = min(range(len(alphas)), key=lambda i: (scores[i], alphas[i]))
    return alphas[winner], scores[winner]


def run_a_validation(paths: ProjectPaths | None = None,
                     cohort_path: Path | None = None,
                     alphas: tuple[float, ...] = DEFAULT_ALPHAS) -> dict:
    paths = paths or ProjectPaths()
    cohort_path = cohort_path or paths.root / "docs" / "provenance" / "week1" / "cohort.csv"
    train, x, y, feature_source = load_cohort_and_training_features(paths, cohort_path)
    fold = train["validation_fold"].to_numpy(dtype=int)
    groups = train["group_id"].to_numpy(dtype=str)
    result_frames = []
    choices = []
    for name in ("median", "direct", "density_mass"):
        predictions = np.full((len(train), 4), np.nan)
        for outer in range(5):
            fit_index = np.flatnonzero(fold != outer)
            val_index = np.flatnonzero(fold == outer)
            if set(groups[fit_index]) & set(groups[val_index]):
                raise ValueError("Outer group leakage")
            if name == "median":
                pred = np.broadcast_to(np.median(y[fit_index][:, [0, 2, 3, 4]], axis=0),
                                       (len(val_index), 4))
                alpha, inner_score = None, None
            else:
                alpha, inner_score = _choose_alpha(name, x[fit_index], y[fit_index],
                                                    groups[fit_index], alphas)
                pred = _fit_predict(name, x[fit_index], y[fit_index], x[val_index], alpha)
            predictions[val_index] = pred
            choices.append({"model": name, "validation_fold": outer,
                            "alpha": alpha, "inner_standardized_mae": inner_score,
                            "validation_size": len(val_index)})
            print(f"{name} fold={outer} n={len(val_index)} alpha={alpha}", flush=True)
        if not np.isfinite(predictions).all():
            raise ValueError(f"Missing or nonfinite {name} OOF prediction")
        frame = pd.DataFrame({"dish_id": train["dish_id"].to_numpy(),
                              "validation_fold": fold, "model": name})
        for j, (target, _, _) in enumerate(NUTRIENTS):
            frame[f"pred_{target}"] = predictions[:, j]
        destination = paths.root / "result" / name / "validation_predictions.csv"
        destination.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(destination, index=False, float_format="%.8f")
        result_frames.append(frame)

    truth = pd.DataFrame({
        "dish_id": train["dish_id"].to_numpy(),
        "validation_fold": fold,
    })
    for target, _, index in NUTRIENTS:
        truth[target] = y[:, index]
    metrics = evaluate_validation(pd.concat(result_frames, ignore_index=True), truth)
    evaluation_dir = paths.root / "result" / "evaluation"
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(evaluation_dir / "validation_metrics.csv", index=False, float_format="%.6f")
    pd.DataFrame(choices).to_csv(evaluation_dir / "validation_alpha_choices.csv", index=False)
    report = {
        "scope": "Training-only grouped out-of-fold validation; official test set not loaded",
        "cohort_count": len(train), "group_count": len(set(groups)),
        "fold_sizes": dict(sorted(Counter(fold.tolist()).items())),
        "feature_sha256": sha256_file(feature_source),
        "cohort_sha256": sha256_file(cohort_path),
        "alpha_grid": list(alphas),
        "inner_folds": 4,
        "metrics": metrics.to_dict(orient="records"),
    }
    write_json(evaluation_dir / "validation_summary.json", report)
    return report
