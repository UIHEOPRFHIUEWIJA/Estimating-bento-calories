"""Tune the strength of ingredient-probability gating in the proportion chain."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from nutrition5k.a_validation import load_cohort_and_training_features
from nutrition5k.ingredient_mass import cross_fit_presence, load_training_mass
from nutrition5k.ingredient_presence import IngredientPresenceModel
from nutrition5k.ingredient_proportion import IngredientProportionModel, normalize_share_scores
from nutrition5k.project_paths import ProjectPaths, write_json

GAMMAS = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)


def mass_model(x, y, alpha):
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    return model.fit(x, y)


def nutrition_from_model(model, x, probabilities, gamma, nutrient_table):
    scores = model.model_.predict(model._design(x, probabilities))
    weighting = np.power(np.clip(probabilities, 0.0, 1.0), gamma)
    shares = normalize_share_scores(scores, model.training_share_prior_, weighting)
    return shares @ nutrient_table


def metrics(truth, prediction):
    result = {}
    for j, name in enumerate(("calories", "fat_g", "carb_g", "protein_g")):
        error = prediction[:, j] - truth[:, j]
        result[name] = {"mae": float(np.mean(np.abs(error))),
                        "rmse": float(np.sqrt(np.mean(error ** 2)))}
    return result


def main():
    started = time.perf_counter()
    paths = ProjectPaths()
    cohort, x, targets, _ = load_cohort_and_training_features(
        paths, paths.root / "docs/provenance/week1/cohort.csv")
    ids = cohort.dish_id.to_numpy(dtype=str)
    folds = cohort.validation_fold.to_numpy(dtype=int)
    groups = cohort.group_id.to_numpy(dtype=str)
    masses, presence, ingredients = load_training_mass(
        paths.processed / "supervision.npz", ids)
    vocab = json.loads((paths.processed / "ingredient_vocabulary.json").read_text(encoding="utf-8"))
    assert [item["ingredient_id"] for item in vocab] == ingredients.tolist()
    nutrient_table = np.asarray([item["nutrition_per_g"] for item in vocab], dtype=float)
    truth = targets[:, [0, 2, 3, 4]]
    choices_source = paths.root / "result/ingredient_rmse_tuning/outer_choices.csv"
    selected_parameters = pd.read_csv(choices_source)
    raw_oof = np.full_like(truth, np.nan)
    calibrated_oof = np.full_like(truth, np.nan)
    candidate_rows, selected_rows = [], []

    with threadpool_limits(limits=4):
        for outer in range(5):
            outer_fit = np.flatnonzero(folds != outer)
            outer_val = np.flatnonzero(folds == outer)
            params = selected_parameters.loc[
                selected_parameters.outer_fold == outer].iloc[0]
            c = float(params.classifier_c)
            mass_alpha = float(params.mass_alpha)
            share_alpha = float(params.share_alpha)
            inner_prediction_by_gamma = {gamma: np.full(len(outer_fit), np.nan)
                                         for gamma in GAMMAS}

            # Compare probability-gating strengths using only inner validation groups.
            for a, b in GroupKFold(n_splits=4).split(
                    x[outer_fit], groups=groups[outer_fit]):
                fit, val = outer_fit[a], outer_fit[b]
                train_p, _, _ = cross_fit_presence(
                    x[fit], presence[fit], groups[fit], n_splits=3, c=c)
                classifier = IngredientPresenceModel(c, 2000, verbose=False).fit(
                    x[fit], presence[fit])
                val_p = classifier.predict_proba(x[val])
                total = np.maximum(mass_model(
                    x[fit], targets[fit, 1], mass_alpha).predict(x[val]), 0)
                share = IngredientProportionModel(
                    share_alpha, True, False).fit(x[fit], masses[fit], train_p)
                for gamma in GAMMAS:
                    composition = nutrition_from_model(
                        share, x[val], val_p, gamma, nutrient_table)
                    inner_prediction_by_gamma[gamma][b] = total * composition[:, 0]

            scores = {}
            for gamma, inner_calories in inner_prediction_by_gamma.items():
                if not np.isfinite(inner_calories).all():
                    raise ValueError("Incomplete inner predictions")
                error = inner_calories - truth[outer_fit, 0]
                scores[gamma] = float(np.sqrt(np.mean(error ** 2)))
                candidate_rows.append({"outer_fold": outer, "gamma": gamma,
                                       "inner_calories_rmse_kcal": scores[gamma]})
            gamma = min(GAMMAS, key=lambda value: (scores[value], value))
            inner_calories = inner_prediction_by_gamma[gamma]
            design = np.column_stack((inner_calories, np.ones(len(inner_calories))))
            slope, intercept = np.linalg.lstsq(
                design, truth[outer_fit, 0], rcond=None)[0]

            # Refit the selected chain on the complete outer training fold.
            train_p, _, _ = cross_fit_presence(
                x[outer_fit], presence[outer_fit], groups[outer_fit], n_splits=4, c=c)
            classifier = IngredientPresenceModel(c, 2000, verbose=False).fit(
                x[outer_fit], presence[outer_fit])
            val_p = classifier.predict_proba(x[outer_val])
            total = np.maximum(mass_model(
                x[outer_fit], targets[outer_fit, 1], mass_alpha).predict(x[outer_val]), 0)
            share = IngredientProportionModel(
                share_alpha, True, False).fit(x[outer_fit], masses[outer_fit], train_p)
            composition = nutrition_from_model(
                share, x[outer_val], val_p, gamma, nutrient_table)
            prediction = total[:, None] * composition
            raw_oof[outer_val] = prediction
            calibrated_oof[outer_val] = prediction
            calibrated_oof[outer_val, 0] = np.maximum(
                slope * prediction[:, 0] + intercept, 0)
            selected_rows.append({"outer_fold": outer, "classifier_c": c,
                                  "mass_alpha": mass_alpha,
                                  "share_alpha": share_alpha,
                                  "selected_gamma": gamma,
                                  "inner_calories_rmse_kcal": scores[gamma],
                                  "calibration_slope": float(slope),
                                  "calibration_intercept_kcal": float(intercept)})
            print(f"outer={outer} selected gamma={gamma} inner_rmse={scores[gamma]:.3f}",
                  flush=True)

    result_dir = paths.root / "result/ingredient_gate_tuning"
    result_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(candidate_rows).to_csv(result_dir / "inner_search.csv", index=False)
    pd.DataFrame(selected_rows).to_csv(result_dir / "outer_choices.csv", index=False)
    frame = pd.DataFrame({"dish_id": ids, "validation_fold": folds})
    for j, name in enumerate(("calories", "fat_g", "carb_g", "protein_g")):
        frame[f"actual_{name}"] = truth[:, j]
        frame[f"raw_{name}"] = raw_oof[:, j]
        frame[f"calibrated_{name}"] = calibrated_oof[:, j]
    frame.to_csv(result_dir / "validation_predictions.csv", index=False,
                 float_format="%.8f")
    write_json(result_dir / "summary.json", {
        "scope": "Local exploratory nested grouped CV on train only; official test not read",
        "post_test_development": True,
        "n_dishes": len(ids), "n_outer_folds": 5, "n_inner_folds": 4,
        "gamma_grid": list(GAMMAS),
        "selection_metric": "inner-fold calorie RMSE in kcal",
        "raw_metrics": metrics(truth, raw_oof),
        "calibrated_metrics": metrics(truth, calibrated_oof),
        "outer_choices": selected_rows,
        "runtime_seconds": time.perf_counter() - started})
    print(json.dumps({"raw": metrics(truth, raw_oof),
                      "calibrated": metrics(truth, calibrated_oof)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
