"""Tune a top-k sparsity constraint for ingredient proportions."""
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
from nutrition5k.ingredient_proportion import IngredientProportionModel
from nutrition5k.project_paths import ProjectPaths, write_json

TOP_K = (5, 7, 10, 15, 30, 100, 555)


def mass_model(x, y, alpha):
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    return model.fit(x, y)


def sparsify(shares, k):
    if k >= shares.shape[1]:
        return shares
    keep = np.argpartition(shares, -k, axis=1)[:, -k:]
    mask = np.zeros_like(shares, dtype=bool)
    np.put_along_axis(mask, keep, True, axis=1)
    result = np.where(mask, shares, 0.0)
    totals = result.sum(axis=1, keepdims=True)
    if (totals <= 0).any():
        raise ValueError("Top-k pruning removed every ingredient share")
    return result / totals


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
    nutrients = np.asarray([item["nutrition_per_g"] for item in vocab], dtype=float)
    truth = targets[:, [0, 2, 3, 4]]
    params_source = paths.root / "result/ingredient_rmse_tuning/outer_choices.csv"
    params_by_fold = pd.read_csv(params_source)
    raw_oof = np.full_like(truth, np.nan)
    calibrated_oof = np.full_like(truth, np.nan)
    count_oof = np.full(len(ids), np.nan)
    search_rows, choice_rows = [], []

    with threadpool_limits(limits=4):
        for outer in range(5):
            outer_fit = np.flatnonzero(folds != outer)
            outer_val = np.flatnonzero(folds == outer)
            params = params_by_fold.loc[params_by_fold.outer_fold == outer].iloc[0]
            c, mass_alpha, share_alpha = (float(params.classifier_c),
                                          float(params.mass_alpha),
                                          float(params.share_alpha))
            inner_predictions = {k: np.full(len(outer_fit), np.nan) for k in TOP_K}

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
                share_model = IngredientProportionModel(
                    share_alpha, True, False).fit(x[fit], masses[fit], train_p)
                base_shares = share_model.predict(x[val], val_p)
                for k in TOP_K:
                    shares = sparsify(base_shares, k)
                    nutrient_density = shares @ nutrients
                    inner_predictions[k][b] = total * nutrient_density[:, 0]

            scores = {}
            for k, prediction in inner_predictions.items():
                if not np.isfinite(prediction).all():
                    raise ValueError("Incomplete inner predictions")
                error = prediction - truth[outer_fit, 0]
                scores[k] = float(np.sqrt(np.mean(error ** 2)))
                search_rows.append({"outer_fold": outer, "top_k": k,
                                    "inner_calories_rmse_kcal": scores[k]})
            k = min(TOP_K, key=lambda value: (scores[value], value))
            design = np.column_stack((inner_predictions[k], np.ones(len(outer_fit))))
            slope, intercept = np.linalg.lstsq(
                design, truth[outer_fit, 0], rcond=None)[0]

            train_p, _, _ = cross_fit_presence(
                x[outer_fit], presence[outer_fit], groups[outer_fit], n_splits=4, c=c)
            classifier = IngredientPresenceModel(c, 2000, verbose=False).fit(
                x[outer_fit], presence[outer_fit])
            val_p = classifier.predict_proba(x[outer_val])
            total = np.maximum(mass_model(
                x[outer_fit], targets[outer_fit, 1], mass_alpha).predict(x[outer_val]), 0)
            share_model = IngredientProportionModel(
                share_alpha, True, False).fit(x[outer_fit], masses[outer_fit], train_p)
            shares = sparsify(share_model.predict(x[outer_val], val_p), k)
            ingredient_masses = shares * total[:, None]
            prediction = ingredient_masses @ nutrients
            raw_oof[outer_val] = prediction
            calibrated_oof[outer_val] = prediction
            calibrated_oof[outer_val, 0] = np.maximum(
                slope * prediction[:, 0] + intercept, 0)
            count_oof[outer_val] = (ingredient_masses > 1.0).sum(axis=1)
            choice_rows.append({"outer_fold": outer, "classifier_c": c,
                                "mass_alpha": mass_alpha,
                                "share_alpha": share_alpha,
                                "selected_top_k": k,
                                "inner_calories_rmse_kcal": scores[k],
                                "calibration_slope": float(slope),
                                "calibration_intercept_kcal": float(intercept)})
            print(f"outer={outer} selected top_k={k} inner_rmse={scores[k]:.3f}",
                  flush=True)

    result_dir = paths.root / "result/ingredient_topk_tuning"
    result_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(search_rows).to_csv(result_dir / "inner_search.csv", index=False)
    pd.DataFrame(choice_rows).to_csv(result_dir / "outer_choices.csv", index=False)
    frame = pd.DataFrame({"dish_id": ids, "validation_fold": folds})
    for j, name in enumerate(("calories", "fat_g", "carb_g", "protein_g")):
        frame[f"actual_{name}"] = truth[:, j]
        frame[f"raw_{name}"] = raw_oof[:, j]
        frame[f"calibrated_{name}"] = calibrated_oof[:, j]
    frame.to_csv(result_dir / "validation_predictions.csv", index=False,
                 float_format="%.8f")
    mean_count = float(np.mean(count_oof))
    write_json(result_dir / "summary.json", {
        "scope": "Local exploratory nested grouped CV on train only; official test not read",
        "post_test_development": True,
        "n_dishes": len(ids), "n_outer_folds": 5, "n_inner_folds": 4,
        "top_k_grid": list(TOP_K),
        "selection_metric": "inner-fold calorie RMSE in kcal",
        "raw_metrics": metrics(truth, raw_oof),
        "calibrated_metrics": metrics(truth, calibrated_oof),
        "mean_predicted_ingredients_over_1g": mean_count,
        "outer_choices": choice_rows,
        "runtime_seconds": time.perf_counter() - started})
    print(json.dumps({"raw": metrics(truth, raw_oof),
                      "calibrated": metrics(truth, calibrated_oof),
                      "mean_predicted_ingredients_over_1g": mean_count}, indent=2),
          flush=True)


if __name__ == "__main__":
    main()
