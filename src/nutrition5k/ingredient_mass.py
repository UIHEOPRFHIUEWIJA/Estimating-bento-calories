"""Cross-fitted ingredient weights and nutrition sums, without test-set access."""
from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .a_validation import load_cohort_and_training_features
from .evaluation import NUTRIENTS, evaluate_validation
from .ingredient_presence import (
    IngredientPresenceModel, load_training_presence, run_all_ingredient_presence,
)
from .project_paths import ProjectPaths, sha256_file, write_json


def load_training_mass(source: Path, dish_ids):
    presence, ingredients = load_training_presence(source, dish_ids)
    with np.load(source, allow_pickle=False) as saved:
        ids = saved["dish_ids"].astype(str)
        masses = saved["ingredient_mass_g"]
    if masses.shape != (len(ids), len(ingredients)):
        raise ValueError("Ingredient mass shape does not match supervision IDs")
    positions = {identifier: i for i, identifier in enumerate(ids)}
    masses = masses[[positions[identifier] for identifier in dish_ids]].astype(np.float64)
    if not np.isfinite(masses).all() or (masses < 0).any():
        raise ValueError("Ingredient masses must be finite and nonnegative")
    if not np.array_equal(masses > 0, presence.astype(bool)):
        raise ValueError("Ingredient mass/presence supervision differs")
    return masses, presence, ingredients


def cross_fit_presence(features, labels, groups, *, n_splits=4, c=1.0, max_iter=2000):
    """Only receives outer-fit rows; no outer-validation labels are accessible here."""
    x, y, groups = np.asarray(features), np.asarray(labels), np.asarray(groups)
    if (x.ndim != 2 or y.ndim != 2 or len(x) != len(y)
            or groups.shape != (len(x),) or len(set(groups)) < n_splits):
        raise ValueError("Cross-fitting needs aligned rows and enough distinct groups")
    probabilities = np.full(y.shape, np.nan, dtype=np.float32)
    assignments = np.full(len(x), -1, dtype=int)
    audit = []
    for inner, (fit, val) in enumerate(GroupKFold(n_splits=n_splits).split(x, groups=groups)):
        if set(groups[fit]) & set(groups[val]):
            raise ValueError("Inner group leakage")
        model = IngredientPresenceModel(c, max_iter, verbose=False).fit(x[fit], y[fit])
        probabilities[val] = model.predict_proba(x[val]).astype(np.float32)
        assignments[val] = inner
        audit.append({"inner_fold": inner, "training_count": len(fit),
                      "validation_count": len(val), "group_overlap_count": 0})
        print(f"  inner={inner}: fit={len(fit)}, held_out={len(val)}", flush=True)
    if not np.isfinite(probabilities).all() or (assignments < 0).any():
        raise ValueError("Missing inner OOF probabilities")
    return probabilities, assignments, audit


class IngredientMassModel:
    """Ridge on image features and optionally ingredient probabilities; clip at zero."""

    def __init__(self, alpha=1000.0, use_probabilities=True):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("Ridge alpha must be positive")
        self.alpha = alpha
        self.use_probabilities = use_probabilities

    def _design(self, features, probabilities):
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or not len(x) or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError("Expected finite image features")
        if not self.use_probabilities:
            return x
        p = np.asarray(probabilities, dtype=np.float64)
        if (p.ndim != 2 or len(p) != len(x) or not np.isfinite(p).all()
                or (p < 0).any() or (p > 1).any()):
            raise ValueError("Expected aligned probabilities in [0, 1]")
        return np.column_stack((x, p))

    def fit(self, features, masses, probabilities=None):
        design = self._design(features, probabilities)
        y = np.asarray(masses, dtype=np.float64)
        if (y.ndim != 2 or len(y) != len(design) or not y.shape[1]
                or not np.isfinite(y).all() or (y < 0).any()):
            raise ValueError("Expected aligned finite nonnegative ingredient masses")
        if self.use_probabilities and np.shape(probabilities)[1] != y.shape[1]:
            raise ValueError("Probability columns must match ingredient mass columns")
        self.seen_ = (y > 0).any(axis=0)
        self.model_ = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
        self.model_.fit(design, y)
        return self

    def predict(self, features, probabilities=None):
        masses = np.maximum(self.model_.predict(self._design(features, probabilities)), 0.0)
        masses[:, ~self.seen_] = 0.0
        if not np.isfinite(masses).all():
            raise ValueError("Nonfinite ingredient mass predictions")
        return masses


def mass_metrics(actual, predicted, total_mass):
    if (actual.shape != predicted.shape or actual.ndim != 2
            or not np.isfinite(actual).all() or not np.isfinite(predicted).all()
            or (actual < 0).any() or (predicted < 0).any()):
        raise ValueError("Weight metrics require aligned finite nonnegative matrices")
    absolute = np.abs(predicted - actual)
    positive = actual > 0
    total_error = predicted.sum(axis=1) - total_mass
    return {
        "n_dishes": len(actual),
        "ingredient_l1_error_g_per_dish": float(absolute.sum(axis=1).mean()),
        "positive_ingredient_mae_g": float(absolute[positive].mean()) if positive.any() else None,
        "false_positive_mass_g_per_dish": float(np.where(~positive, predicted, 0).sum(axis=1).mean()),
        "total_mass_mae_g": float(np.abs(total_error).mean()),
        "total_mass_rmse_g": float(np.sqrt(np.mean(total_error ** 2))),
        "total_mass_bias_g": float(total_error.mean()),
        "mean_true_total_mass_g": float(np.mean(total_mass)),
        "mean_predicted_total_mass_g": float(predicted.sum(axis=1).mean()),
    }


def run_ingredient_chain(paths: ProjectPaths | None = None,
                         cohort_path: Path | None = None, *, alpha=1000.0,
                         inner_folds=4, c=1.0, max_iter=2000) -> dict:
    """Five outer folds; regenerate inner OOF probabilities separately in each fit set."""
    if not np.isfinite(alpha) or alpha <= 0 or inner_folds < 2:
        raise ValueError("Expected positive alpha and at least two inner folds")
    paths = paths or ProjectPaths()
    cohort_path = cohort_path or paths.root / "docs/provenance/week1/cohort.csv"
    started = time.perf_counter()
    run_all_ingredient_presence(paths, cohort_path, c=c, max_iter=max_iter)
    cohort, x, targets, feature_source = load_cohort_and_training_features(paths, cohort_path)
    ids = cohort["dish_id"].to_numpy(dtype=str)
    folds = cohort["validation_fold"].to_numpy(dtype=int)
    if cohort["group_id"].isna().any() or cohort["group_id"].str.strip().eq("").any():
        raise ValueError("Missing training group IDs")
    groups = cohort["group_id"].to_numpy(dtype=str)
    supervision_source = paths.processed / "supervision.npz"
    masses, presence, ingredients = load_training_mass(supervision_source, ids)
    vocabulary_source = paths.processed / "ingredient_vocabulary.json"
    vocabulary = json.loads(vocabulary_source.read_text(encoding="utf-8"))
    if [item["ingredient_id"] for item in vocabulary] != ingredients.tolist():
        raise ValueError("Nutrition dictionary ingredient order mismatch")
    nutrients_per_g = np.asarray([item["nutrition_per_g"] for item in vocabulary], dtype=float)
    if (nutrients_per_g.shape != (len(ingredients), 4)
            or not np.isfinite(nutrients_per_g).all() or (nutrients_per_g < 0).any()):
        raise ValueError("Invalid per-gram nutrition dictionary")
    mass_difference = masses.sum(axis=1) - targets[:, 1]
    mass_discrepancies = [{"dish_id": str(ids[i]),
                           "ingredient_sum_g": float(masses[i].sum()),
                           "whole_dish_mass_g": float(targets[i, 1]),
                           "difference_g": float(mass_difference[i])}
                          for i in np.flatnonzero(np.abs(mass_difference) > 0.01)]
    # These outer-held-out probabilities are ONLY for outer validation predictions.
    with np.load(paths.features / "ingredient_presence/oof.npz", allow_pickle=False) as saved:
        if saved["dish_ids"].tolist() != ids.tolist() or saved["ingredient_ids"].tolist() != ingredients.tolist():
            raise ValueError("OOF ingredient IDs differ from training cohort")
        outer_probabilities = saved["probabilities"]
    predictions = {name: np.full(masses.shape, np.nan, dtype=np.float64)
                   for name in ("chain", "ingredient_mass_direct")}
    fold_rows, audits = [], []
    with threadpool_limits(limits=4):
        for outer in range(5):
            fit, val = np.flatnonzero(folds != outer), np.flatnonzero(folds == outer)
            if set(groups[fit]) & set(groups[val]):
                raise ValueError("Outer group leakage")
            print(f"ingredient mass outer={outer}: fit={len(fit)}, validation={len(val)}", flush=True)
            inner_p, inner_assignment, inner_audit = cross_fit_presence(
                x[fit], presence[fit], groups[fit], n_splits=inner_folds,
                c=c, max_iter=max_iter)
            cache = paths.local / "ingredient_chain" / f"outer_{outer}_inner_oof.npz"
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, probabilities=inner_p, dish_ids=ids[fit],
                                ingredient_ids=ingredients, inner_fold=inner_assignment,
                                group_ids=groups[fit], outer_validation_fold=np.asarray(outer))
            models = {}
            for name, use_p in (("chain", True), ("ingredient_mass_direct", False)):
                model = IngredientMassModel(alpha, use_p).fit(x[fit], masses[fit], inner_p)
                pred = model.predict(x[val], outer_probabilities[val])
                predictions[name][val] = pred
                models[name] = model
                fold_rows.append({"model": name, "validation_fold": outer,
                                  **mass_metrics(masses[val], pred, targets[val, 1])})
            model_path = paths.local / "models/ingredient_mass" / f"fold_{outer}.joblib"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({"models": models, "ingredient_ids": ingredients,
                         "fit_dish_ids": ids[fit], "validation_fold": outer}, model_path)
            audits.append({"outer_fold": outer, "training_count": len(fit),
                           "validation_count": len(val), "group_overlap_count": 0,
                           "inner_folds": inner_audit,
                           "inner_cache": str(cache.relative_to(paths.root).as_posix()),
                           "inner_cache_sha256": sha256_file(cache),
                           "model_path": str(model_path.relative_to(paths.root).as_posix()),
                           "model_sha256": sha256_file(model_path)})
    for pred in predictions.values():
        if not np.isfinite(pred).all() or (pred < 0).any():
            raise ValueError("Incomplete ingredient weight OOF predictions")
    output = paths.features / "ingredient_mass/oof.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, dish_ids=ids, ingredient_ids=ingredients, validation_fold=folds,
                        chain_mass_g=predictions["chain"],
                        direct_mass_g=predictions["ingredient_mass_direct"])
    truth = pd.DataFrame({"dish_id": ids, "validation_fold": folds})
    for nutrient, _, index in NUTRIENTS:
        truth[nutrient] = targets[:, index]
    nutrient_frames, summary_metrics = [], []
    for name, pred in predictions.items():
        summary_metrics.append({"model": name, **mass_metrics(masses, pred, targets[:, 1])})
        nutrient_pred = pred @ nutrients_per_g
        frame = pd.DataFrame({"dish_id": ids, "validation_fold": folds, "model": name})
        for j, (nutrient, _, _) in enumerate(NUTRIENTS):
            frame[f"pred_{nutrient}"] = nutrient_pred[:, j]
        destination = paths.root / "result" / name / "validation_predictions.csv"
        destination.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(destination, index=False, float_format="%.8f")
        nutrient_frames.append(frame)
    # Existing baseline outputs are read, never overwritten or retrained here.
    baseline_sources = {}
    for name in ("direct", "density_mass"):
        source = paths.root / "result" / name / "validation_predictions.csv"
        if source.is_file():
            nutrient_frames.append(pd.read_csv(source))
            baseline_sources[name] = sha256_file(source)
    comparison = evaluate_validation(pd.concat(nutrient_frames, ignore_index=True), truth)
    result_dir = paths.root / "result/ingredient_mass"
    result_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_metrics).to_csv(result_dir / "weight_metrics.csv", index=False,
                                        float_format="%.8f")
    pd.DataFrame(fold_rows).to_csv(result_dir / "fold_metrics.csv", index=False, float_format="%.8f")
    comparison.to_csv(result_dir / "nutrition_comparison.csv", index=False, float_format="%.8f")
    # Oracle is only a label/dictionary consistency diagnostic, not a model result.
    oracle = masses @ nutrients_per_g
    oracle_mae = dict(zip((name for name, _, _ in NUTRIENTS),
                         np.abs(oracle - targets[:, [0, 2, 3, 4]]).mean(axis=0).tolist()))
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Preliminary training-only five-fold cross-fitted ingredient weight estimates",
              "official_test_features_loaded": False, "official_test_rows_used": False,
              "cohort_count": len(ids), "ingredient_count": len(ingredients),
              "mass_matrix_shape": list(masses.shape), "ridge_alpha": alpha,
              "classifier_C": c, "inner_folds": inner_folds,
              "hyperparameter_selection": "Fixed initial settings, not tuned for ingredient mass",
              "mass_model": "StandardScaler + multioutput Ridge; per-ingredient negatives clipped to zero",
              "chain_inputs": "512 image features + 555 ingredient probabilities",
              "probability_training_scope": "Inner group OOF within each outer training set",
              "hard_presence_gate": False, "probability_multiplier": False,
              "weight_metrics": summary_metrics,
              "nutrition_metrics": comparison.to_dict(orient="records"),
              "oracle_dictionary_label_mae_not_a_model": oracle_mae,
              "mass_label_consistency": {
                  "count_with_sum_difference_above_0_01_g": len(mass_discrepancies),
                  "max_absolute_difference_g": float(np.abs(mass_difference).max()),
                  "dishes": mass_discrepancies,
                  "handling": "Keep original ingredient and whole-dish labels; no new exclusions or corrections"},
              "outer_folds": audits,
              "environment": {name: importlib.metadata.version(name)
                              for name in ("numpy", "pandas", "scikit-learn")},
              "input_sha256": {"cohort": sha256_file(cohort_path),
                               "features": sha256_file(feature_source),
                               "supervision": sha256_file(supervision_source),
                               "vocabulary": sha256_file(vocabulary_source),
                               "outer_probabilities": sha256_file(paths.features / "ingredient_presence/oof.npz"),
                               "baseline_predictions": baseline_sources},
              "mass_predictions_sha256": sha256_file(output),
              "runtime_seconds": round(time.perf_counter() - started, 3)}
    write_json(result_dir / "summary.json", report)
    return report
