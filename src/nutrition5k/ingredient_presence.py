"""Training-only ingredient probabilities from the shared frozen RGB features."""
from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .a_validation import load_cohort_and_training_features
from .project_paths import ProjectPaths, sha256_file, write_json


def load_training_presence(source: Path, dish_ids: np.ndarray):
    """Select training supervision by ID, never by an assumed row order."""
    requested = np.asarray(dish_ids, dtype=str)
    if requested.ndim != 1 or not len(requested) or len(set(requested)) != len(requested):
        raise ValueError("Requested training dish IDs must be nonempty and unique")
    with np.load(source, allow_pickle=False) as data:
        ids = data["dish_ids"].astype(str)
        splits = data["splits"].astype(str)
        ingredients = data["ingredient_ids"].astype(str)
        presence = data["ingredient_presence"]
    if (ids.ndim != 1 or splits.shape != ids.shape
            or len(set(ids)) != len(ids) or np.any(ids == "")):
        raise ValueError("Invalid or duplicate supervision dish IDs")
    if (ingredients.ndim != 1 or not len(ingredients)
            or len(set(ingredients)) != len(ingredients) or np.any(ingredients == "")):
        raise ValueError("Invalid or duplicate ingredient IDs")
    if presence.shape != (len(ids), len(ingredients)):
        raise ValueError("Ingredient presence shape does not match IDs")
    positions = {identifier: i for i, identifier in enumerate(ids)}
    missing = set(requested) - set(positions)
    if missing:
        raise ValueError(f"Training IDs absent from supervision: {sorted(missing)}")
    selected = np.asarray([positions[identifier] for identifier in requested])
    if np.any(splits[selected] != "train"):
        raise ValueError("Requested training ID belongs to a non-training split")
    labels = presence[selected]
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Ingredient presence labels must be binary")
    return labels.astype(np.uint8), ingredients


class IngredientPresenceModel:
    """One binary Logistic per ingredient, with training-only constant fallbacks."""

    def __init__(self, c: float = 1.0, max_iter: int = 2000):
        if not np.isfinite(c) or c <= 0 or max_iter < 1:
            raise ValueError("C must be positive and max_iter must be at least one")
        self.c = c
        self.max_iter = max_iter

    def fit(self, features, labels):
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels)
        if (x.ndim != 2 or not x.shape[0] or not x.shape[1]
                or not np.isfinite(x).all() or y.ndim != 2
                or y.shape[0] != x.shape[0] or not y.shape[1]
                or not np.isin(y, [0, 1]).all()):
            raise ValueError("Expected finite feature rows and aligned binary labels")
        self.scaler_ = StandardScaler().fit(x)
        standardized = self.scaler_.transform(x)
        self.positive_counts_ = y.sum(axis=0).astype(int)
        self.models_ = []
        self.status_ = []
        for j, positive_count in enumerate(self.positive_counts_):
            if positive_count in (0, len(y)):
                self.models_.append(float(positive_count == len(y)))
                self.status_.append("constant_absent" if positive_count == 0
                                    else "constant_present")
            else:
                model = LogisticRegression(C=self.c, solver="lbfgs",
                                           max_iter=self.max_iter, tol=1e-4)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always", ConvergenceWarning)
                    model.fit(standardized, y[:, j])
                if any(issubclass(item.category, ConvergenceWarning) for item in caught):
                    raise RuntimeError(f"Logistic did not converge for ingredient column {j}")
                self.models_.append(model)
                self.status_.append("logistic")
            if (j + 1) % 100 == 0 or j + 1 == y.shape[1]:
                print(f"ingredient classifiers: {j + 1}/{y.shape[1]}", flush=True)
        return self

    def predict_proba(self, features):
        if not hasattr(self, "models_"):
            raise ValueError("Fit the ingredient model before predicting")
        x = np.asarray(features, dtype=np.float64)
        if (x.ndim != 2 or x.shape[1] != self.scaler_.n_features_in_
                or not len(x) or not np.isfinite(x).all()):
            raise ValueError("Prediction features must be finite with the fitted feature width")
        standardized = self.scaler_.transform(x)
        probabilities = np.empty((len(x), len(self.models_)), dtype=np.float64)
        for j, model in enumerate(self.models_):
            probabilities[:, j] = (model if isinstance(model, float)
                                   else model.predict_proba(standardized)[:, 1])
        if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
                or (probabilities > 1).any()):
            raise ValueError("Invalid ingredient probabilities")
        return probabilities


def ingredient_metrics(labels, probabilities, ingredient_ids, names, statuses, fit_counts):
    """Report ranking and fixed-0.5 diagnostics; no validation-based tuning."""
    actual = labels.astype(bool)
    predicted = probabilities >= 0.5
    tp = np.sum(actual & predicted, axis=0)
    fp = np.sum(~actual & predicted, axis=0)
    fn = np.sum(actual & ~predicted, axis=0)
    positive = actual.sum(axis=0)
    ap = [float(average_precision_score(actual[:, j], probabilities[:, j]))
          if positive[j] else None for j in range(actual.shape[1])]
    rows = pd.DataFrame({
        "ingredient_id": ingredient_ids, "ingredient_name": names,
        "fit_status": statuses, "training_positive_count": fit_counts,
        "validation_positive_count": positive,
        "true_positives_at_0_5": tp, "false_positives_at_0_5": fp,
        "false_negatives_at_0_5": fn, "average_precision": ap,
    })
    total_tp, total_fp, total_fn = int(tp.sum()), int(fp.sum()), int(fn.sum())
    valid_ap = [value for value in ap if value is not None]
    report = {
        "threshold": 0.5,
        "micro_precision_at_0_5": total_tp / max(total_tp + total_fp, 1),
        "micro_recall_at_0_5": total_tp / max(total_tp + total_fn, 1),
        "micro_f1_at_0_5": 2 * total_tp / max(2 * total_tp + total_fp + total_fn, 1),
        "micro_average_precision": (float(average_precision_score(actual.ravel(),
                                                                     probabilities.ravel()))
                                    if actual.any() else None),
        "macro_average_precision_on_validation_positive_labels": (
            float(np.mean(valid_ap)) if valid_ap else None),
        "validation_positive_ingredient_count": int((positive > 0).sum()),
        "validation_positive_ingredients_unseen_in_training": int(
            ((positive > 0) & (fit_counts == 0)).sum()),
        "brier_score_all_cells": float(np.mean((probabilities - labels) ** 2)),
    }
    return rows, report


def run_ingredient_presence(paths: ProjectPaths | None = None,
                            cohort_path: Path | None = None, *, fold: int = 0,
                            c: float = 1.0, max_iter: int = 2000) -> dict:
    """Fit one frozen outer fold and save only its held-out probabilities."""
    if fold not in range(5):
        raise ValueError("Expected a frozen outer fold from 0 through 4")
    paths = paths or ProjectPaths()
    cohort_path = cohort_path or paths.root / "docs/provenance/week1/cohort.csv"
    started = time.perf_counter()
    cohort, x, _, feature_source = load_cohort_and_training_features(paths, cohort_path)
    ids = cohort["dish_id"].to_numpy(dtype=str)
    supervision_source = paths.processed / "supervision.npz"
    labels, ingredient_ids = load_training_presence(supervision_source, ids)
    vocabulary_source = paths.processed / "ingredient_vocabulary.json"
    vocabulary = json.loads(vocabulary_source.read_text(encoding="utf-8"))
    if ([item["ingredient_id"] for item in vocabulary] != ingredient_ids.tolist()
            or [item["index"] for item in vocabulary] != list(range(len(ingredient_ids)))):
        raise ValueError("Ingredient vocabulary order differs from supervision")
    folds = cohort["validation_fold"].to_numpy(dtype=int)
    if cohort["group_id"].isna().any() or cohort["group_id"].str.strip().eq("").any():
        raise ValueError("Training rows require nonempty group IDs")
    groups = cohort["group_id"].to_numpy(dtype=str)
    fit_index, val_index = np.flatnonzero(folds != fold), np.flatnonzero(folds == fold)
    if set(groups[fit_index]) & set(groups[val_index]):
        raise ValueError("Outer group leakage")
    print(f"fold={fold}: fit={len(fit_index)}, validation={len(val_index)}, "
          f"features={x.shape[1]}, ingredients={labels.shape[1]}", flush=True)
    with threadpool_limits(limits=4):
        model = IngredientPresenceModel(c=c, max_iter=max_iter).fit(
            x[fit_index], labels[fit_index])
        probabilities = model.predict_proba(x[val_index]).astype(np.float32)
    names = [item["name"] for item in vocabulary]
    metrics_table, metrics = ingredient_metrics(
        labels[val_index], probabilities, ingredient_ids, names,
        model.status_, model.positive_counts_)
    output = paths.features / "ingredient_presence" / f"fold_{fold}.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".npz.tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, probabilities=probabilities,
                            dish_ids=ids[val_index], ingredient_ids=ingredient_ids,
                            validation_fold=folds[val_index], fit_dish_ids=ids[fit_index])
    temporary.replace(output)
    model_path = paths.local / "models" / "ingredient_presence" / f"fold_{fold}.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "ingredient_ids": ingredient_ids,
                 "fit_dish_ids": ids[fit_index], "validation_fold": fold}, model_path)
    result_dir = paths.root / "result" / "ingredient_presence" / f"fold_{fold}"
    result_dir.mkdir(parents=True, exist_ok=True)
    metrics_table.to_csv(result_dir / "ingredient_metrics.csv", index=False,
                         float_format="%.8f")
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "One outer validation fold of ingredient presence; not a nutrition estimate",
        "validation_fold": fold,
        "training_count": len(fit_index), "validation_count": len(val_index),
        "training_group_count": len(set(groups[fit_index])),
        "validation_group_count": len(set(groups[val_index])),
        "group_overlap_count": 0,
        "feature_dim": x.shape[1], "ingredient_count": len(ingredient_ids),
        "probability_shape": list(probabilities.shape),
        "probability_dtype": str(probabilities.dtype),
        "probabilities_finite_and_in_unit_interval": True,
        "model": {"classifier": "independent binary LogisticRegression",
                  "C": c, "penalty": "l2", "solver": "lbfgs", "max_iter": max_iter,
                  "tol": 1e-4, "class_weight": None,
                  "standard_scaler_fit_scope": "outer training rows only",
                  "hyperparameter_selection": "fixed initial baseline; no validation tuning",
                  "convergence_warning_count": 0,
                  "logistic_ingredient_count": model.status_.count("logistic"),
                  "constant_absent_count": model.status_.count("constant_absent"),
                  "constant_present_count": model.status_.count("constant_present")},
        "official_test_features_loaded": False, "official_test_rows_used": False,
        "environment": {package: importlib.metadata.version(package)
                        for package in ("numpy", "pandas", "scikit-learn", "joblib")},
        "metrics": metrics,
        "paths": {"probabilities": str(output.relative_to(paths.root).as_posix()),
                  "model": str(model_path.relative_to(paths.root).as_posix())},
        "sha256": {"cohort": sha256_file(cohort_path),
                   "training_features": sha256_file(feature_source),
                   "supervision": sha256_file(supervision_source),
                   "vocabulary": sha256_file(vocabulary_source),
                   "probabilities": sha256_file(output),
                   "model": sha256_file(model_path)},
        "runtime_seconds": round(time.perf_counter() - started, 3),
    }
    write_json(result_dir / "summary.json", report)
    return report
