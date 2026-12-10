"""Evaluate fold-local calorie calibration for refined mass-alpha choices."""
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


def mass_model(x, y, alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x, y)


def metrics(truth, pred):
    result = {}
    for j, name in enumerate(("calories", "fat_g", "carb_g", "protein_g")):
        err = pred[:, j] - truth[:, j]
        result[name] = {"mae": float(np.mean(np.abs(err))),
                        "rmse": float(np.sqrt(np.mean(err ** 2)))}
    return result


def main():
    paths = ProjectPaths()
    cohort, x, targets, _ = load_cohort_and_training_features(
        paths, paths.root / "docs/provenance/week1/cohort.csv")
    ids = cohort.dish_id.to_numpy(dtype=str)
    folds = cohort.validation_fold.to_numpy(dtype=int)
    groups = cohort.group_id.to_numpy(dtype=str)
    masses, presence, ingredients = load_training_mass(paths.processed / "supervision.npz", ids)
    vocab = json.loads((paths.processed / "ingredient_vocabulary.json").read_text(encoding="utf-8"))
    assert [item["ingredient_id"] for item in vocab] == ingredients.tolist()
    nutrients = np.asarray([item["nutrition_per_g"] for item in vocab], dtype=float)
    truth = targets[:, [0, 2, 3, 4]]
    choices = pd.read_csv(paths.root / "result/ingredient_mass_alpha_refinement/outer_choices.csv")
    raw = np.full_like(truth, np.nan)
    calibrated = np.full_like(truth, np.nan)
    calibration_rows = []

    with threadpool_limits(limits=4):
        for outer in range(5):
            train_idx, val_idx = np.flatnonzero(folds != outer), np.flatnonzero(folds == outer)
            row = choices.loc[choices.outer_fold == outer].iloc[0]
            c, mass_alpha, share_alpha = (float(row.classifier_c),
                                          float(row.selected_mass_alpha),
                                          float(row.share_alpha))
            inner_pred = np.full(len(train_idx), np.nan)
            for a, b in GroupKFold(n_splits=4).split(x[train_idx], groups=groups[train_idx]):
                fit, val = train_idx[a], train_idx[b]
                train_p, _, _ = cross_fit_presence(
                    x[fit], presence[fit], groups[fit], n_splits=3, c=c)
                classifier = IngredientPresenceModel(c, 2000, verbose=False).fit(x[fit], presence[fit])
                val_p = classifier.predict_proba(x[val])
                total = np.maximum(mass_model(x[fit], targets[fit, 1], mass_alpha)
                                   .predict(x[val]), 0)
                shares = IngredientProportionModel(share_alpha, True, False).fit(
                    x[fit], masses[fit], train_p).predict(x[val], val_p)
                inner_pred[b] = total * (shares @ nutrients)[:, 0]
            assert np.isfinite(inner_pred).all()
            slope, intercept = np.linalg.lstsq(
                np.column_stack((inner_pred, np.ones(len(inner_pred)))),
                truth[train_idx, 0], rcond=None)[0]

            train_p, _, _ = cross_fit_presence(
                x[train_idx], presence[train_idx], groups[train_idx], n_splits=4, c=c)
            classifier = IngredientPresenceModel(c, 2000, verbose=False).fit(
                x[train_idx], presence[train_idx])
            val_p = classifier.predict_proba(x[val_idx])
            total = np.maximum(mass_model(x[train_idx], targets[train_idx, 1], mass_alpha)
                               .predict(x[val_idx]), 0)
            shares = IngredientProportionModel(share_alpha, True, False).fit(
                x[train_idx], masses[train_idx], train_p).predict(x[val_idx], val_p)
            raw[val_idx] = total[:, None] * (shares @ nutrients)
            calibrated[val_idx] = raw[val_idx]
            calibrated[val_idx, 0] = np.maximum(slope * raw[val_idx, 0] + intercept, 0)
            calibration_rows.append({"outer_fold": outer, "mass_alpha": mass_alpha,
                                     "slope": float(slope), "intercept_kcal": float(intercept)})
            print(f"outer={outer} slope={slope:.5f} intercept={intercept:.3f}", flush=True)

    result_dir = paths.root / "result/ingredient_mass_alpha_refinement"
    pd.DataFrame(calibration_rows).to_csv(result_dir / "calibration_choices.csv", index=False)
    frame = pd.DataFrame({"dish_id": ids, "validation_fold": folds})
    for j, name in enumerate(("calories", "fat_g", "carb_g", "protein_g")):
        frame[f"actual_{name}"] = truth[:, j]
        frame[f"raw_{name}"] = raw[:, j]
        frame[f"calibrated_{name}"] = calibrated[:, j]
    frame.to_csv(result_dir / "calibrated_validation_predictions.csv", index=False,
                 float_format="%.8f")
    write_json(result_dir / "calibration_summary.json", {
        "scope": "Exploratory fold-local affine calibration using training only; official test not read",
        "raw_metrics": metrics(truth, raw), "calibrated_metrics": metrics(truth, calibrated),
        "fold_calibrations": calibration_rows})
    print(json.dumps({"raw": metrics(truth, raw), "calibrated": metrics(truth, calibrated)},
                     indent=2), flush=True)


if __name__ == "__main__":
    main()
