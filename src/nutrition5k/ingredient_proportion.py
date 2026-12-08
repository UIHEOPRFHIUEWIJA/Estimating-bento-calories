"""Allocate a predicted meal weight with nonnegative, unit-sum ingredient shares."""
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .a_validation import load_cohort_and_training_features
from .evaluation import NUTRIENTS, evaluate_validation
from .ingredient_mass import IngredientMassModel, cross_fit_presence, load_training_mass, mass_metrics
from .ingredient_presence import load_presence_fold, run_ingredient_presence
from .project_paths import ProjectPaths, sha256_file, write_json


PROPORTION_VARIANTS = (
    ("proportion_image", False, False),
    ("proportion_chain_features", True, False),
    ("proportion_chain", True, True),
)


def shares_from_mass(masses):
    """Normalize by ingredient mass sum, keeping source whole-meal labels separate."""
    values = np.asarray(masses, dtype=np.float64)
    if (values.ndim != 2 or not len(values) or not values.shape[1]
            or not np.isfinite(values).all() or (values < 0).any()
            or (values.sum(axis=1) <= 0).any()):
        raise ValueError("Share targets need finite nonnegative ingredient masses and positive sums")
    return values / values.sum(axis=1, keepdims=True)


def normalize_share_scores(scores, prior, probabilities=None):
    """Clip, optionally probability-weight, then normalize; use train-only fallbacks."""
    values = np.asarray(scores, dtype=np.float64)
    prior = np.asarray(prior, dtype=np.float64)
    if (values.ndim != 2 or not len(values) or not np.isfinite(values).all()
            or prior.shape != (values.shape[1],) or not np.isfinite(prior).all()
            or (prior < 0).any() or not np.isclose(prior.sum(), 1)):
        raise ValueError("Expected finite share scores and a unit-sum nonnegative training prior")
    values = np.maximum(values, 0.0)
    # A class with zero training mass may not acquire weight through fallback.
    values[:, prior == 0] = 0.0
    fallback = np.broadcast_to(prior, values.shape).copy()
    if probabilities is not None:
        p = np.asarray(probabilities, dtype=np.float64)
        if (p.shape != values.shape or not np.isfinite(p).all()
                or (p < 0).any() or (p > 1).any()):
            raise ValueError("Expected matching ingredient probabilities in [0, 1]")
        values *= p
        fallback *= p
    empty = values.sum(axis=1) <= 1e-15
    values[empty] = fallback[empty]
    still_empty = values.sum(axis=1) <= 1e-15
    values[still_empty] = prior
    result = values / values.sum(axis=1, keepdims=True)
    if (not np.isfinite(result).all() or (result < 0).any()
            or not np.allclose(result.sum(axis=1), 1, rtol=0, atol=1e-12)):
        raise ValueError("Invalid normalized ingredient shares")
    return result


class IngredientProportionModel(IngredientMassModel):
    """Ridge targets ingredient shares; make predictions nonnegative and unit-sum."""

    def __init__(self, alpha=1000.0, use_probabilities=True, probability_weighting=False):
        super().__init__(alpha, use_probabilities)
        if probability_weighting and not use_probabilities:
            raise ValueError("Probability weighting requires ingredient probabilities")
        self.probability_weighting = probability_weighting

    def fit(self, features, masses, probabilities=None):
        fractions = shares_from_mass(masses)
        self.training_share_prior_ = fractions.mean(axis=0)
        super().fit(features, fractions, probabilities)
        return self

    def predict(self, features, probabilities=None):
        scores = self.model_.predict(self._design(features, probabilities))
        return normalize_share_scores(
            scores, self.training_share_prior_,
            probabilities if self.probability_weighting else None)


def allocate_mass(shares, predicted_total_mass):
    shares = np.asarray(shares, dtype=np.float64)
    total = np.asarray(predicted_total_mass, dtype=np.float64)
    if (shares.ndim != 2 or total.shape != (len(shares),)
            or not np.isfinite(shares).all() or not np.isfinite(total).all()
            or (shares < 0).any() or (total < 0).any()
            or not np.allclose(shares.sum(axis=1), 1, rtol=0, atol=1e-12)):
        raise ValueError("Allocation requires unit-sum shares and finite nonnegative total weights")
    return shares * total[:, None]


def run_proportion_validation(paths: ProjectPaths | None = None,
                              cohort_path: Path | None = None, *, alpha=1000.0,
                              inner_folds=4, c=1.0, max_iter=2000) -> dict:
    """Run fixed-setting outer folds, sharing the same mass head across all new paths."""
    if not np.isfinite(alpha) or alpha <= 0 or inner_folds < 2:
        raise ValueError("Expected positive Ridge alpha and at least two inner folds")
    paths = paths or ProjectPaths()
    cohort_path = cohort_path or paths.root / "docs/provenance/week1/cohort.csv"
    started = time.perf_counter()
    cohort, x, targets, feature_source = load_cohort_and_training_features(paths, cohort_path)
    ids = cohort["dish_id"].to_numpy(dtype=str)
    folds = cohort["validation_fold"].to_numpy(dtype=int)
    if cohort["group_id"].isna().any() or cohort["group_id"].str.strip().eq("").any():
        raise ValueError("Training rows require nonempty group IDs")
    groups = cohort["group_id"].to_numpy(dtype=str)
    supervision_source = paths.processed / "supervision.npz"
    masses, presence, ingredients = load_training_mass(supervision_source, ids)
    true_shares = shares_from_mass(masses)
    vocabulary_source = paths.processed / "ingredient_vocabulary.json"
    vocabulary = json.loads(vocabulary_source.read_text(encoding="utf-8"))
    if [item["ingredient_id"] for item in vocabulary] != ingredients.tolist():
        raise ValueError("Ingredient dictionary order differs from supervision")
    nutrient_table = np.asarray([item["nutrition_per_g"] for item in vocabulary], dtype=float)
    if (nutrient_table.shape != (len(ingredients), 4) or not np.isfinite(nutrient_table).all()
            or (nutrient_table < 0).any()):
        raise ValueError("Invalid nutrition-per-gram dictionary")
    hashes = {"cohort": sha256_file(cohort_path), "training_features": sha256_file(feature_source),
              "supervision": sha256_file(supervision_source), "vocabulary": sha256_file(vocabulary_source)}
    predicted_total = np.full(len(ids), np.nan)
    predicted_shares = {name: np.full(masses.shape, np.nan) for name, _, _ in PROPORTION_VARIANTS}
    density_predictions = np.full((len(ids), 4), np.nan)
    result_dir = paths.root / "result/ingredient_proportion"
    audits = []
    with threadpool_limits(limits=4):
        for outer in range(5):
            fit, val = np.flatnonzero(folds != outer), np.flatnonzero(folds == outer)
            if set(groups[fit]) & set(groups[val]):
                raise ValueError("Outer group leakage")
            print(f"proportions outer={outer}: fit={len(fit)}, validation={len(val)}", flush=True)
            fold_summary = paths.root / "result/ingredient_presence" / f"fold_{outer}/summary.json"
            if not fold_summary.is_file():
                run_ingredient_presence(paths, cohort_path, fold=outer, c=c, max_iter=max_iter)
            val_p, outer_report = load_presence_fold(
                paths, cohort, ingredients, outer, c=c, max_iter=max_iter, hashes=hashes)
            inner_p, inner_assignment, inner_audit = cross_fit_presence(
                x[fit], presence[fit], groups[fit], n_splits=inner_folds, c=c, max_iter=max_iter)
            cache = paths.local / "ingredient_proportion" / f"outer_{outer}_inner_oof.npz"
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache, probabilities=inner_p, dish_ids=ids[fit],
                                ingredient_ids=ingredients, group_ids=groups[fit],
                                inner_fold=inner_assignment, outer_validation_fold=outer)
            # One shared mass prediction, fit without validation labels or ingredient truth.
            total_model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            total_model.fit(x[fit], targets[fit, 1])
            predicted_total[val] = np.maximum(total_model.predict(x[val]), 0)
            density_model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            density_model.fit(x[fit], targets[fit][:, [0, 2, 3, 4]] / targets[fit][:, [1]])
            density_predictions[val] = np.maximum(density_model.predict(x[val]), 0)
            models = {}
            for name, use_p, weighting in PROPORTION_VARIANTS:
                model = IngredientProportionModel(alpha, use_p, weighting).fit(
                    x[fit], masses[fit], inner_p)
                predicted_shares[name][val] = model.predict(x[val], val_p)
                models[name] = model
            model_path = paths.local / "models/ingredient_proportion" / f"fold_{outer}.joblib"
            model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({"total_model": total_model, "density_model": density_model,
                         "proportion_models": models, "ingredient_ids": ingredients,
                         "fit_dish_ids": ids[fit], "validation_fold": outer}, model_path)
            audits.append({"outer_fold": outer, "training_count": len(fit), "validation_count": len(val),
                           "group_overlap_count": 0, "inner_folds": inner_audit,
                           "outer_probability_sha256": outer_report["sha256"]["probabilities"],
                           "inner_cache": str(cache.relative_to(paths.root).as_posix()),
                           "inner_cache_sha256": sha256_file(cache),
                           "model": str(model_path.relative_to(paths.root).as_posix()),
                           "model_sha256": sha256_file(model_path)})
    if (not np.isfinite(predicted_total).all() or (predicted_total < 0).any()
            or not np.isfinite(density_predictions).all()):
        raise ValueError("Incomplete mass or density OOF predictions")
    nutrient_predictions = {"density_shared_mass": predicted_total[:, None] * density_predictions}
    weights, weight_rows, fold_rows, diagnostics = {}, [], [], []
    for name, shares in predicted_shares.items():
        weights[name] = allocate_mass(shares, predicted_total)
        nutrient_predictions[name] = weights[name] @ nutrient_table
        weight_rows.append({"model": name, **mass_metrics(masses, weights[name], targets[:, 1]),
                            "share_l1_error_per_dish": float(np.abs(shares - true_shares).sum(axis=1).mean()),
                            "mean_predicted_ingredient_count_above_1g": float((weights[name] > 1).sum(axis=1).mean()),
                            "max_share_sum_error": float(np.abs(shares.sum(axis=1) - 1).max()),
                            "max_total_mass_allocation_error_g": float(np.abs(weights[name].sum(axis=1)-predicted_total).max())})
        diagnostics.append({"model": name,
                            "true_mass_composition_diagnostic_mae_kcal": float(np.abs(
                                targets[:, 1] * (shares @ nutrient_table)[:, 0] - targets[:, 0]).mean())})
        for outer in range(5):
            val = folds == outer
            fold_rows.append({"model": name, "validation_fold": outer,
                              **mass_metrics(masses[val], weights[name][val], targets[val, 1])})
    output = paths.features / "ingredient_proportion/oof.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, dish_ids=ids, ingredient_ids=ingredients, validation_fold=folds,
                        predicted_total_mass_g=predicted_total, predicted_density=density_predictions,
                        **{name + "_shares": s for name, s in predicted_shares.items()},
                        **{name + "_mass_g": m for name, m in weights.items()})
    truth = pd.DataFrame({"dish_id": ids, "validation_fold": folds})
    for name, _, index in NUTRIENTS:
        truth[name] = targets[:, index]
    frames, original_hashes = [], {}
    for name, prediction in nutrient_predictions.items():
        frame = pd.DataFrame({"dish_id": ids, "validation_fold": folds, "model": name})
        for j, (target, _, _) in enumerate(NUTRIENTS):
            frame[f"pred_{target}"] = prediction[:, j]
        destination = result_dir / name / "validation_predictions.csv"
        destination.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(destination, index=False, float_format="%.8f")
        frames.append(frame)
    for name in ("direct", "density_mass", "ingredient_mass_direct", "chain"):
        source = paths.root / "result" / name / "validation_predictions.csv"
        if source.is_file():
            frames.append(pd.read_csv(source))
            original_hashes[name] = sha256_file(source)
    comparison = evaluate_validation(pd.concat(frames, ignore_index=True), truth)
    comparison.to_csv(result_dir / "nutrition_comparison.csv", index=False, float_format="%.8f")
    pd.DataFrame(weight_rows).to_csv(result_dir / "weight_metrics.csv", index=False, float_format="%.8f")
    pd.DataFrame(fold_rows).to_csv(result_dir / "fold_weight_metrics.csv", index=False, float_format="%.8f")
    new_frames = pd.concat([frame for frame in frames if frame["model"].iloc[0] in nutrient_predictions], ignore_index=True)
    fold_nutrients = []
    for outer in range(5):
        metrics = evaluate_validation(new_frames.loc[new_frames.validation_fold == outer],
                                      truth.loc[truth.validation_fold == outer])
        metrics["validation_fold"] = outer
        fold_nutrients.append(metrics)
    pd.concat(fold_nutrients, ignore_index=True).to_csv(result_dir / "fold_nutrition_metrics.csv", index=False,
                                                     float_format="%.8f")
    error = predicted_total - targets[:, 1]
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Fixed-setting exploratory grouped OOF comparison; no official test evaluation",
              "cohort_count": len(ids), "ingredient_count": len(ingredients),
              "ridge_alpha": alpha, "classifier_C": c, "inner_folds": inner_folds,
              "hyperparameter_selection": "Fixed before this experiment; no parameter search",
              "official_test_rows_used": False, "official_test_features_loaded": False,
              "mass_head_shared_across_all_new_methods": True,
              "share_training_target": "ingredient_mass_g / sum_of_ingredient_mass_g for each dish",
              "normalization": "Clip Ridge share scores at zero, zero unseen ingredients, optionally multiply by predicted probabilities, then divide by row sum",
              "fallback": "Outer-training mean ingredient shares, probability-weighted when feasible; no validation labels",
              "variants": [{"model": name, "probability_features": use_p,
                            "probability_weighting": weighting} for name, use_p, weighting in PROPORTION_VARIANTS],
              "total_mass_metrics": {"mae_g": float(np.abs(error).mean()),
                                     "rmse_g": float(np.sqrt(np.mean(error**2))),
                                     "mean_true_mass_g": float(targets[:, 1].mean()),
                                     "mean_predicted_mass_g": float(predicted_total.mean())},
              "weight_metrics": weight_rows, "nutrition_metrics": comparison.to_dict(orient="records"),
              "true_mass_diagnostic_not_model_results": diagnostics,
              "max_ingredient_vs_total_label_difference_g": float(np.abs(masses.sum(axis=1)-targets[:, 1]).max()),
              "outer_folds": audits, "input_sha256": hashes,
              "original_prediction_sha256": original_hashes, "output_sha256": sha256_file(output),
              "environment": {package: importlib.metadata.version(package)
                              for package in ("numpy", "pandas", "scikit-learn")},
              "runtime_seconds": round(time.perf_counter()-started, 3)}
    write_json(result_dir / "summary.json", report)
    return report
