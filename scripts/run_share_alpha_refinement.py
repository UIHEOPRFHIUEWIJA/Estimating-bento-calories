"""Refine ingredient-share Ridge alpha between the prior coarse candidates."""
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

SHARE_ALPHAS = (500.0, 1000.0, 2000.0, 3000.0, 5000.0, 7000.0, 10000.0, 15000.0)


def mass_model(x, y, alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x, y)


def metric(y, p):
    err = p - y
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2)))}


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
    mass_choices = pd.read_csv(paths.root / "result/ingredient_mass_alpha_refinement/outer_choices.csv")
    c_choices = pd.read_csv(paths.root / "result/ingredient_rmse_tuning/outer_choices.csv")
    oof = np.full_like(truth, np.nan)
    choices, searches = [], []

    with threadpool_limits(limits=4):
        for outer in range(5):
            train_idx, val_idx = np.flatnonzero(folds != outer), np.flatnonzero(folds == outer)
            c = float(c_choices.loc[c_choices.outer_fold == outer].iloc[0].classifier_c)
            mass_alpha = float(mass_choices.loc[
                mass_choices.outer_fold == outer].iloc[0].selected_mass_alpha)
            squared = {alpha: 0.0 for alpha in SHARE_ALPHAS}
            n = 0
            for inner, (a, b) in enumerate(GroupKFold(n_splits=4).split(
                    x[train_idx], groups=groups[train_idx])):
                fit, val = train_idx[a], train_idx[b]
                train_p, _, _ = cross_fit_presence(
                    x[fit], presence[fit], groups[fit], n_splits=3, c=c)
                classifier = IngredientPresenceModel(c, 2000, verbose=False).fit(x[fit], presence[fit])
                val_p = classifier.predict_proba(x[val])
                total = np.maximum(mass_model(x[fit], targets[fit, 1], mass_alpha)
                                   .predict(x[val]), 0)
                for alpha in SHARE_ALPHAS:
                    share = IngredientProportionModel(alpha, True, False).fit(
                        x[fit], masses[fit], train_p).predict(x[val], val_p)
                    pred = total * (share @ nutrients)[:, 0]
                    err = pred - truth[val, 0]
                    squared[alpha] += float(np.sum(err ** 2))
                n += len(val)
                print(f"outer={outer} inner={inner} complete", flush=True)

            scores = {alpha: float(np.sqrt(value / n)) for alpha, value in squared.items()}
            selected = min(SHARE_ALPHAS, key=lambda alpha: (scores[alpha], alpha))
            for alpha, score in scores.items():
                searches.append({"outer_fold": outer, "share_alpha": alpha,
                                 "inner_calories_rmse_kcal": score})
            train_p, _, _ = cross_fit_presence(
                x[train_idx], presence[train_idx], groups[train_idx], n_splits=4, c=c)
            classifier = IngredientPresenceModel(c, 2000, verbose=False).fit(
                x[train_idx], presence[train_idx])
            val_p = classifier.predict_proba(x[val_idx])
            total = np.maximum(mass_model(x[train_idx], targets[train_idx, 1], mass_alpha)
                               .predict(x[val_idx]), 0)
            share = IngredientProportionModel(selected, True, False).fit(
                x[train_idx], masses[train_idx], train_p).predict(x[val_idx], val_p)
            oof[val_idx] = total[:, None] * (share @ nutrients)
            choices.append({"outer_fold": outer, "classifier_c": c,
                            "mass_alpha": mass_alpha, "selected_share_alpha": selected,
                            "inner_calories_rmse_kcal": scores[selected]})
            print(f"outer={outer} selected share_alpha={selected}", flush=True)

    assert np.isfinite(oof).all()
    result_dir = paths.root / "result/ingredient_share_alpha_refinement"
    result_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(searches).to_csv(result_dir / "inner_search.csv", index=False)
    pd.DataFrame(choices).to_csv(result_dir / "outer_choices.csv", index=False)
    frame = pd.DataFrame({"dish_id": ids, "validation_fold": folds})
    result = {}
    for j, name in enumerate(("calories", "fat_g", "carb_g", "protein_g")):
        frame[f"actual_{name}"] = truth[:, j]
        frame[f"pred_{name}"] = oof[:, j]
        result[name] = metric(truth[:, j], oof[:, j])
    frame.to_csv(result_dir / "validation_predictions.csv", index=False, float_format="%.8f")
    write_json(result_dir / "summary.json", {
        "scope": "Exploratory nested grouped CV on training data only; official test not read",
        "post_test_development": True, "n_dishes": len(ids), "share_alpha_grid": SHARE_ALPHAS,
        "fixed_other_parameters": "per outer-fold choices from prior RMSE and mass-alpha searches",
        "selection_metric": "inner pooled calorie RMSE", "metrics": result,
        "outer_choices": choices})
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
