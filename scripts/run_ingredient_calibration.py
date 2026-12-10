"""Locally evaluate fold-local linear calibration for the tuned ingredient chain."""
from __future__ import annotations

import json
from pathlib import Path
import sys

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
from nutrition5k.ingredient_proportion import IngredientProportionModel
from nutrition5k.project_paths import ProjectPaths, write_json


def fitted_mass_model(x, y, alpha):
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    return model.fit(x, y)


def metrics(truth, prediction):
    result = {}
    for j, name in enumerate(("calories", "fat_g", "carb_g", "protein_g")):
        error = prediction[:, j] - truth[:, j]
        result[name] = {"mae": float(np.mean(np.abs(error))),
                        "rmse": float(np.sqrt(np.mean(error ** 2)))}
    return result


def main():
    paths = ProjectPaths()
    cohort_path = paths.root / "docs/provenance/week1/cohort.csv"
    cohort, x, targets, _ = load_cohort_and_training_features(paths, cohort_path)
    ids = cohort.dish_id.to_numpy(dtype=str)
    folds = cohort.validation_fold.to_numpy(dtype=int)
    groups = cohort.group_id.to_numpy(dtype=str)
    masses, presence, ingredients = load_training_mass(paths.processed / "supervision.npz", ids)
    vocabulary = json.loads((paths.processed / "ingredient_vocabulary.json").read_text(encoding="utf-8"))
    assert [item["ingredient_id"] for item in vocabulary] == ingredients.tolist()
    nutrients = np.asarray([item["nutrition_per_g"] for item in vocabulary], dtype=float)
    truth = targets[:, [0, 2, 3, 4]]
    choices = pd.read_csv(paths.root / "result/ingredient_rmse_tuning/outer_choices.csv")
    raw_oof = np.full_like(truth, np.nan)
    calibrated_oof = np.full_like(truth, np.nan)
    calibration_rows = []

    with threadpool_limits(limits=4):
        for outer in range(5):
            outer_fit = np.flatnonzero(folds != outer)
            outer_val = np.flatnonzero(folds == outer)
            c_row = choices.loc[choices.outer_fold == outer].iloc[0]
            c, mass_alpha, share_alpha = (float(c_row.classifier_c),
                                          float(c_row.mass_alpha),
                                          float(c_row.share_alpha))

            # Inner group-CV predictions train only the calorie calibration layer.
            inner_prediction = np.full(len(outer_fit), np.nan)
            inner_groups = groups[outer_fit]
            for a, b in GroupKFold(n_splits=4).split(x[outer_fit], groups=inner_groups):
                fit, val = outer_fit[a], outer_fit[b]
                train_p, _, _ = cross_fit_presence(
                    x[fit], presence[fit], groups[fit], n_splits=3, c=c)
                classifier = IngredientPresenceModel(c, 2000, verbose=False).fit(
                    x[fit], presence[fit])
                val_p = classifier.predict_proba(x[val])
                total_model = fitted_mass_model(x[fit], targets[fit, 1], mass_alpha)
                total = np.maximum(total_model.predict(x[val]), 0)
                share_model = IngredientProportionModel(share_alpha, True, False).fit(
                    x[fit], masses[fit], train_p)
                composition = share_model.predict(x[val], val_p) @ nutrients
                inner_prediction[b] = total * composition[:, 0]
            assert np.isfinite(inner_prediction).all()
            design = np.column_stack((inner_prediction, np.ones(len(inner_prediction))))
            slope, intercept = np.linalg.lstsq(design, truth[outer_fit, 0], rcond=None)[0]

            # Fit the selected ingredient model on the full outer training fold.
            train_p, _, _ = cross_fit_presence(
                x[outer_fit], presence[outer_fit], groups[outer_fit], n_splits=4, c=c)
            classifier = IngredientPresenceModel(c, 2000, verbose=False).fit(
                x[outer_fit], presence[outer_fit])
            val_p = classifier.predict_proba(x[outer_val])
            total_model = fitted_mass_model(
                x[outer_fit], targets[outer_fit, 1], mass_alpha)
            total = np.maximum(total_model.predict(x[outer_val]), 0)
            share_model = IngredientProportionModel(share_alpha, True, False).fit(
                x[outer_fit], masses[outer_fit], train_p)
            composition = share_model.predict(x[outer_val], val_p) @ nutrients
            prediction = total[:, None] * composition
            raw_oof[outer_val] = prediction
            calibrated_oof[outer_val] = prediction
            calibrated_oof[outer_val, 0] = np.maximum(
                slope * prediction[:, 0] + intercept, 0)
            calibration_rows.append({"outer_fold": outer, "classifier_c": c,
                                     "mass_alpha": mass_alpha,
                                     "share_alpha": share_alpha,
                                     "calibration_slope": float(slope),
                                     "calibration_intercept_kcal": float(intercept),
                                     "calibration_training_count": len(outer_fit)})
            print(f"outer={outer} slope={slope:.5f} intercept={intercept:.3f}", flush=True)

    result_dir = paths.root / "result/ingredient_rmse_tuning"
    frame = pd.DataFrame({"dish_id": ids, "validation_fold": folds})
    for j, name in enumerate(("calories", "fat_g", "carb_g", "protein_g")):
        frame[f"actual_{name}"] = truth[:, j]
        frame[f"raw_{name}"] = raw_oof[:, j]
        frame[f"calibrated_{name}"] = calibrated_oof[:, j]
    frame.to_csv(result_dir / "calibrated_validation_predictions.csv", index=False,
                 float_format="%.8f")
    pd.DataFrame(calibration_rows).to_csv(result_dir / "calibration_choices.csv", index=False)
    write_json(result_dir / "calibration_summary.json", {
        "scope": "Local exploratory grouped outer CV; training-only fold-local affine calibration; no official test read",
        "raw_metrics": metrics(truth, raw_oof),
        "calibrated_metrics": metrics(truth, calibrated_oof),
        "fold_calibrations": calibration_rows,
        "note": "Only calorie output receives the affine calibration, fit on inner-fold OOF predictions."
    })
    print(json.dumps({"raw": metrics(truth, raw_oof),
                      "calibrated": metrics(truth, calibrated_oof)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
